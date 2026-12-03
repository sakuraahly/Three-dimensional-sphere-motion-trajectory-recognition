//! Process-local bounded SPSC ring for small `Copy` frame descriptors.
//!
//! [`channel`] splits one preallocated ring into a [`Producer`] and a
//! [`Consumer`]. Exactly one of each exists per ring: the endpoints are
//! single-owner and deliberately not `Clone`. `try_push`/`try_pop` never
//! allocate, block, overwrite a queued value, or silently drop one; a full ring
//! hands the submitted value back to the producer.
//!
//! # Memory ordering
//!
//! Slot ownership moves between the two threads exactly once per lap:
//!
//! * **Publish**: the producer writes the slot, then stores the new `tail` with
//!   `Release`. The consumer's `Acquire` load of `tail` makes the slot contents
//!   visible before it reads them.
//! * **Reuse**: the consumer reads the slot, then stores the new `head` with
//!   `Release`. The producer's `Acquire` load of `head` (taken before it
//!   overwrites that slot) synchronizes with the store, so the overwrite cannot
//!   race with the consumer's read of the previous value.
//!
//! Both cursors use wrapping arithmetic. A ring never holds more than
//! `capacity` values and `capacity <= isize::MAX`, so the wrapped difference
//! `tail - head` is exact.

use std::cell::UnsafeCell;
use std::fmt;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Returned by [`channel`] when `capacity` is zero, not a power of two, or too
/// large for the descriptor type, or when the slot allocation fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidCapacity(pub usize);

impl fmt::Display for InvalidCapacity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cannot allocate a ring of {} slots for this descriptor type",
            self.0
        )
    }
}

impl std::error::Error for InvalidCapacity {}

struct Slot<T> {
    value: UnsafeCell<MaybeUninit<T>>,
}

// SAFETY: `&Slot<T>` is never handed out. Slots are reached only through
// `Shared`, and the only holders of `Shared` are the one `Producer` and one
// `Consumer` made by `channel`. A given slot is written only by the producer
// and read only by the consumer; the release/acquire cursor pair documented at
// the top of this module guarantees those accesses never overlap in time.
// `T: Send` suffices because the value crosses threads by value.
unsafe impl<T: Send> Sync for Slot<T> {}

struct Shared<T> {
    slots: Box<[Slot<T>]>,
    mask: usize,
    capacity: usize,
    /// Next slot the consumer will read; written only by the consumer.
    head: AtomicUsize,
    /// Next slot the producer will write; written only by the producer.
    tail: AtomicUsize,
}

/// Creates a ring of `capacity` preallocated slots.
///
/// `capacity` must be a power of two (1 is allowed) and small enough that the
/// slot array is addressable and allocatable. Every slot is allocated here.
/// Descriptors must have a nonzero size. Pushing and popping perform no heap allocation.
pub fn channel<T: Copy + Send>(
    capacity: usize,
) -> Result<(Producer<T>, Consumer<T>), InvalidCapacity> {
    if !capacity.is_power_of_two() {
        return Err(InvalidCapacity(capacity));
    }
    let slot_size = std::mem::size_of::<Slot<T>>();
    if slot_size == 0 || capacity > (isize::MAX as usize) / slot_size {
        return Err(InvalidCapacity(capacity));
    }

    let mut slots = Vec::new();
    slots
        .try_reserve_exact(capacity)
        .map_err(|_| InvalidCapacity(capacity))?;
    for _ in 0..capacity {
        slots.push(Slot {
            value: UnsafeCell::new(MaybeUninit::uninit()),
        });
    }
    let shared = Arc::new(Shared {
        slots: slots.into_boxed_slice(),
        mask: capacity - 1,
        capacity,
        head: AtomicUsize::new(0),
        tail: AtomicUsize::new(0),
    });

    Ok((
        Producer {
            shared: Arc::clone(&shared),
            cursor: 0,
        },
        Consumer { shared, cursor: 0 },
    ))
}

/// Single-owner producing half of a ring. Deliberately not `Clone`.
pub struct Producer<T> {
    shared: Arc<Shared<T>>,
    /// Mirrors `shared.tail`; kept locally so a publish is one atomic store.
    cursor: usize,
}

impl<T: Copy + Send> Producer<T> {
    /// Appends `value` at the tail. When the ring is full nothing is written
    /// and the submitted value is returned unchanged.
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        let shared = &*self.shared;
        let head = shared.head.load(Ordering::Acquire);
        if self.cursor.wrapping_sub(head) == shared.capacity {
            return Err(value);
        }

        let idx = self.cursor & shared.mask;
        // SAFETY: `cursor - head < capacity`, so this slot is not one of the
        // queued entries in `head..cursor`. The `Acquire` load of `head`
        // synchronizes with the consumer's `Release` store that freed it, so
        // no read of the previous value can still be in flight.
        unsafe {
            (*shared.slots[idx].value.get()).write(value);
        }

        self.cursor = self.cursor.wrapping_add(1);
        // Release: publishes the slot contents to the consumer.
        shared.tail.store(self.cursor, Ordering::Release);
        Ok(())
    }
}

/// Single-owner consuming half of a ring. Deliberately not `Clone`.
pub struct Consumer<T> {
    shared: Arc<Shared<T>>,
    /// Mirrors `shared.head`; kept locally so a release is one atomic store.
    cursor: usize,
}

impl<T: Copy + Send> Consumer<T> {
    /// Removes and returns the oldest queued value, or `None` when empty.
    pub fn try_pop(&mut self) -> Option<T> {
        let shared = &*self.shared;
        let tail = shared.tail.load(Ordering::Acquire);
        if tail == self.cursor {
            return None;
        }

        let idx = self.cursor & shared.mask;
        // SAFETY: `tail != cursor` means the producer published this slot with
        // its `Release` store, and our `Acquire` load synchronizes with it, so
        // the value is fully initialized. The slot is not written again until
        // we release it below.
        let value = unsafe { (*shared.slots[idx].value.get()).assume_init_read() };

        self.cursor = self.cursor.wrapping_add(1);
        // Release: hands an empty slot back to the producer for reuse.
        shared.head.store(self.cursor, Ordering::Release);
        Some(value)
    }
}
