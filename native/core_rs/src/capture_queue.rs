//! Process-local single-stream frame queue: fixed-length byte slots plus a
//! copyable [`FrameInfo`] descriptor.
//!
//! [`channel`] preallocates `capacity` slots, each holding exactly `frame_len`
//! bytes, and splits the queue into one [`CaptureProducer`] and one
//! [`CaptureConsumer`]. Both halves are single-owner and deliberately not
//! `Clone`. Submitting and consuming return immediately on a full or empty queue.
//!
//! # Rings
//!
//! Two SPSC rings from [`crate::frame_ring`] move slot ownership:
//!
//! * the **ready ring** carries a [`FrameInfo`] plus its slot index from the
//!   producer to the consumer, and
//! * the **free-index ring** carries freed slot indices back to the producer.
//!   It is seeded with every index at creation, so ready, free and in-callback
//!   slots always sum to `capacity`.
//!
//! Both rings have the same capacity, so a free index acquired by `try_submit`
//! guarantees room in the ready ring.
//!
//! # Copy and borrow
//!
//! `try_submit` validates the slice, copies it once into a preallocated slot,
//! then publishes the descriptor. `try_consume` lends the slot bytes to the
//! callback as `&[u8]` and returns the slot to the free ring afterwards. The
//! slot-return guard is declared before the read guard, so on unwinding (a
//! panicking callback) the read lock is released first and the slot is
//! published for reuse second. An `RwLock` is poisoned only by a panicking
//! *write* guard; the producer's write guard overwrites the whole slot with a
//! validated exact-length copy, so reuse fully repairs a poisoned slot.
//!
//! # Accounting
//!
//! Sequences start at 0 and advance by one for every valid submit attempt.
//! Attempts rejected because no slot was free still consume a sequence and
//! update the timestamp of the last valid attempt; they are counted by
//! [`CaptureProducer::dropped_full`]. A wrong-length slice and an earlier
//! timestamp are rejected before any state changes, so they consume nothing.
//! Timestamps must be nondecreasing; equal values are accepted. Sequences wrap
//! on `u64` overflow.
use crate::frame_ring;
use std::fmt;
use std::sync::{Arc, RwLock};

/// Descriptor of one successfully queued frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInfo {
    /// Submit-attempt sequence, starting at 0 and wrapping on `u64` overflow.
    pub sequence: u64,
    /// Producer-supplied capture timestamp in nanoseconds.
    pub timestamp_ns: u64,
}
/// Returned by [`channel`] when the requested queue cannot be created.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreateError {
    InvalidCapacity { capacity: usize },
    InvalidFrameLen { frame_len: usize },
    CapacityOverflow { capacity: usize, frame_len: usize },
    AllocationFailed { capacity: usize, frame_len: usize },
}

impl fmt::Display for CreateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CreateError::InvalidCapacity { capacity } => {
                write!(
                    f,
                    "capture queue capacity must be a nonzero power of two, got {capacity}"
                )
            }
            CreateError::InvalidFrameLen { frame_len } => {
                write!(
                    f,
                    "capture queue frame_len must be positive, got {frame_len}"
                )
            }
            CreateError::CapacityOverflow {
                capacity,
                frame_len,
            } => write!(
                f,
                "{capacity} slots of {frame_len} bytes exceed addressable memory"
            ),
            CreateError::AllocationFailed {
                capacity,
                frame_len,
            } => write!(
                f,
                "could not preallocate {capacity} slots of {frame_len} bytes"
            ),
        }
    }
}

impl std::error::Error for CreateError {}
/// Returned by [`CaptureProducer::try_submit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    /// The slice length differs from the queue's fixed `frame_len`.
    InvalidLength { expected: usize, actual: usize },
    /// The timestamp is earlier than the last valid attempt.
    TimestampRegression { previous: u64, attempted: u64 },
    /// No free slot was available; the attempt consumed `sequence` and was
    /// counted by [`CaptureProducer::dropped_full`].
    Full { sequence: u64 },
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SubmitError::InvalidLength { expected, actual } => {
                write!(f, "expected a frame of {expected} bytes, got {actual}")
            }
            SubmitError::TimestampRegression {
                previous,
                attempted,
            } => write!(
                f,
                "timestamp {attempted} ns is earlier than the last valid attempt ({previous} ns)"
            ),
            SubmitError::Full { sequence } => {
                write!(
                    f,
                    "no free slot at submit attempt, sequence {sequence} dropped"
                )
            }
        }
    }
}

impl std::error::Error for SubmitError {}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadyEntry {
    info: FrameInfo,
    index: usize,
}

struct ReturnSlot<'a> {
    free: &'a mut frame_ring::Producer<usize>,
    index: usize,
}

impl Drop for ReturnSlot<'_> {
    fn drop(&mut self) {
        // The pool capacity equals the free-ring capacity and this index is not
        // in the ready ring, so the free ring always has room for it.
        self.free
            .try_push(self.index)
            .expect("a consumed slot has room in the free ring");
    }
}
/// Creates a queue of `capacity` slots, each holding exactly `frame_len` bytes.
///
/// `capacity` must be a nonzero power of two and the total byte count must fit
/// in memory; every slot and both rings are preallocated here. After this
/// call, submitting and consuming perform no heap allocation.
pub fn channel(
    capacity: usize,
    frame_len: usize,
) -> Result<(CaptureProducer, CaptureConsumer), CreateError> {
    if capacity == 0 || !capacity.is_power_of_two() {
        return Err(CreateError::InvalidCapacity { capacity });
    }
    if frame_len == 0 {
        return Err(CreateError::InvalidFrameLen { frame_len });
    }
    capacity
        .checked_mul(frame_len)
        .filter(|&total| total <= isize::MAX as usize)
        .ok_or(CreateError::CapacityOverflow {
            capacity,
            frame_len,
        })?;

    let alloc_error = CreateError::AllocationFailed {
        capacity,
        frame_len,
    };

    let mut slots: Vec<RwLock<Vec<u8>>> = Vec::new();
    slots.try_reserve_exact(capacity).map_err(|_| alloc_error)?;
    for _ in 0..capacity {
        let mut bytes: Vec<u8> = Vec::new();
        bytes
            .try_reserve_exact(frame_len)
            .map_err(|_| alloc_error)?;
        bytes.resize(frame_len, 0);
        slots.push(RwLock::new(bytes));
    }
    let pool: Arc<[RwLock<Vec<u8>>]> = slots.into();

    let (ready_tx, ready_rx) =
        frame_ring::channel::<ReadyEntry>(capacity).map_err(|_| alloc_error)?;
    let (mut free_tx, free_rx) = frame_ring::channel::<usize>(capacity).map_err(|_| alloc_error)?;
    for index in 0..capacity {
        free_tx
            .try_push(index)
            .expect("seeding a free ring with exactly capacity indices cannot overflow");
    }

    Ok((
        CaptureProducer {
            pool: Arc::clone(&pool),
            frame_len,
            free: free_rx,
            ready: ready_tx,
            next_sequence: 0,
            last_timestamp: None,
            dropped_full: 0,
        },
        CaptureConsumer {
            pool,
            free: free_tx,
            ready: ready_rx,
        },
    ))
}
/// Single-owner producing half of a capture queue. Deliberately not `Clone`.
pub struct CaptureProducer {
    pool: Arc<[RwLock<Vec<u8>>]>,
    frame_len: usize,
    free: frame_ring::Consumer<usize>,
    ready: frame_ring::Producer<ReadyEntry>,
    next_sequence: u64,
    last_timestamp: Option<u64>,
    dropped_full: u64,
}
impl CaptureProducer {
    /// Validates `bytes`, copies them once into a free slot, and publishes a
    /// descriptor. When no slot is free the attempt consumes a sequence,
    /// updates the timestamp of the last valid attempt, increments the drop count, and
    /// returns [`SubmitError::Full`]; nothing is written or queued.
    pub fn try_submit(
        &mut self,
        timestamp_ns: u64,
        bytes: &[u8],
    ) -> Result<FrameInfo, SubmitError> {
        if bytes.len() != self.frame_len {
            return Err(SubmitError::InvalidLength {
                expected: self.frame_len,
                actual: bytes.len(),
            });
        }
        if let Some(previous) = self.last_timestamp {
            if timestamp_ns < previous {
                return Err(SubmitError::TimestampRegression {
                    previous,
                    attempted: timestamp_ns,
                });
            }
        }

        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.wrapping_add(1);
        self.last_timestamp = Some(timestamp_ns);
        let Some(index) = self.free.try_pop() else {
            self.dropped_full = self.dropped_full.saturating_add(1);
            return Err(SubmitError::Full { sequence });
        };

        {
            // Poison recovery is safe here: the slot is fully overwritten below
            // with an exact-length copy, whatever state a panicked writer left.
            let mut slot = self.pool[index]
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            slot.copy_from_slice(bytes);
        }

        let info = FrameInfo {
            sequence,
            timestamp_ns,
        };
        self.ready
            .try_push(ReadyEntry { info, index })
            .expect("a reserved slot has room in the ready ring");
        Ok(info)
    }

    /// Number of valid submit attempts rejected because no slot was free.
    pub fn dropped_full(&self) -> u64 {
        self.dropped_full
    }
}
/// Single-owner consuming half of a capture queue. Deliberately not `Clone`.
pub struct CaptureConsumer {
    pool: Arc<[RwLock<Vec<u8>>]>,
    free: frame_ring::Producer<usize>,
    ready: frame_ring::Consumer<ReadyEntry>,
}

impl CaptureConsumer {
    /// Dequeues the oldest frame and lends its bytes to `f`. The slot returns
    /// to the free ring when `f` returns, even if `f` panics. Returns `None`
    /// when the queue is empty.
    pub fn try_consume<R>(&mut self, f: impl FnOnce(FrameInfo, &[u8]) -> R) -> Option<R> {
        let entry = self.ready.try_pop()?;
        let out = {
            // Declared before the read guard: on unwind the read guard drops
            // first, then the slot index is published for reuse.
            let _return_slot = ReturnSlot {
                free: &mut self.free,
                index: entry.index,
            };
            let slot = &self.pool[entry.index];
            // Read guards never poison; recovery covers a poisoned write.
            let bytes = slot.read().unwrap_or_else(|poisoned| poisoned.into_inner());
            f(entry.info, &bytes[..])
        };
        Some(out)
    }
}
