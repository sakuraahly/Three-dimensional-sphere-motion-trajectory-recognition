//! Hardware-independent tests for the single-stream capture queue.

use sphere_core::capture_queue::{channel, CreateError, SubmitError};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const FRAME_LEN: usize = 64;
const TIMEOUT: Duration = Duration::from_secs(15);

fn pattern(frame: u64) -> [u8; FRAME_LEN] {
    let id = frame.to_le_bytes();
    std::array::from_fn(|i| id[i % id.len()].wrapping_add((i as u8).wrapping_mul(31)))
}

#[test]
fn rejects_invalid_layout_before_allocating() {
    assert_eq!(
        channel(0, FRAME_LEN).err(),
        Some(CreateError::InvalidCapacity { capacity: 0 })
    );
    assert_eq!(
        channel(3, FRAME_LEN).err(),
        Some(CreateError::InvalidCapacity { capacity: 3 })
    );
    assert_eq!(
        channel(4, 0).err(),
        Some(CreateError::InvalidFrameLen { frame_len: 0 })
    );
    assert_eq!(
        channel(4, usize::MAX / 2 + 1).err(),
        Some(CreateError::CapacityOverflow {
            capacity: 4,
            frame_len: usize::MAX / 2 + 1
        }),
    );
}

#[test]
fn one_slot_copies_input_and_reuses_storage() {
    let (mut tx, mut rx) = channel(1, FRAME_LEN).unwrap();
    assert!(rx.try_consume(|_, _| ()).is_none());

    let mut source = pattern(9);
    let first = tx.try_submit(100, &source).unwrap();
    source.fill(0);
    assert_eq!(
        rx.try_consume(|info, bytes| (info, bytes == pattern(9))),
        Some((first, true))
    );

    let second = tx.try_submit(101, &pattern(10)).unwrap();
    assert_eq!(second.sequence, 1);
    assert_eq!(
        rx.try_consume(|info, bytes| (info, bytes == pattern(10))),
        Some((second, true))
    );
    assert_eq!(tx.dropped_full(), 0);
}

#[test]
fn full_pool_keeps_previous_frames_and_advances_capture_clock() {
    let (mut tx, mut rx) = channel(2, FRAME_LEN).unwrap();
    let first = tx.try_submit(10, &pattern(1)).unwrap();
    let second = tx.try_submit(20, &pattern(2)).unwrap();
    assert_eq!(
        tx.try_submit(30, &pattern(3)),
        Err(SubmitError::Full { sequence: 2 })
    );
    assert_eq!(
        rx.try_consume(|meta, data| (meta, data == pattern(1))),
        Some((first, true))
    );
    assert_eq!(
        tx.try_submit(99, &[0]),
        Err(SubmitError::InvalidLength {
            expected: FRAME_LEN,
            actual: 1
        })
    );
    assert_eq!(
        tx.try_submit(29, &pattern(4)),
        Err(SubmitError::TimestampRegression {
            previous: 30,
            attempted: 29
        }),
    );
    let reused = tx.try_submit(30, &pattern(5)).unwrap();
    assert_eq!(reused.sequence, 3);
    assert_eq!(
        rx.try_consume(|meta, data| (meta, data == pattern(2))),
        Some((second, true))
    );
    assert_eq!(
        rx.try_consume(|meta, data| (meta, data == pattern(5))),
        Some((reused, true))
    );
    assert!(rx.try_consume(|_, _| ()).is_none());
    assert_eq!(tx.dropped_full(), 1);
}

#[test]
fn panicking_consumer_returns_its_slot() {
    let (mut tx, mut rx) = channel(1, FRAME_LEN).unwrap();
    tx.try_submit(10, &pattern(1)).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        rx.try_consume(|_, _| panic!("deliberate callback panic"));
    }));
    assert!(result.is_err());
    let next = tx.try_submit(20, &pattern(2)).unwrap();
    assert_eq!(
        rx.try_consume(|meta, data| (meta, data == pattern(2))),
        Some((next, true))
    );
}

#[test]
fn a_borrowed_slot_is_unavailable_to_the_producer() {
    let (mut tx, mut rx) = channel(1, FRAME_LEN).unwrap();
    let (entered_tx, entered_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    tx.try_submit(10, &pattern(1)).unwrap();
    let worker = thread::spawn(move || {
        assert!(rx
            .try_consume(|_, data| {
                assert_eq!(data, pattern(1));
                entered_tx.send(()).unwrap();
                resume_rx.recv_timeout(TIMEOUT).unwrap();
                assert_eq!(data, pattern(1));
            })
            .is_some());
        rx
    });

    entered_rx.recv_timeout(TIMEOUT).unwrap();
    assert_eq!(
        tx.try_submit(20, &pattern(2)),
        Err(SubmitError::Full { sequence: 1 })
    );
    resume_tx.send(()).unwrap();
    let mut rx = worker.join().unwrap();
    let next = tx.try_submit(30, &pattern(3)).unwrap();
    assert_eq!(next.sequence, 2);
    assert_eq!(
        rx.try_consume(|meta, data| (meta, data == pattern(3))),
        Some((next, true))
    );
}

#[test]
fn concurrent_consumer_preserves_payload_timestamps_and_drop_accounting() {
    const COUNT: u64 = 10_000;
    let (mut tx, mut rx) = channel(4, FRAME_LEN).unwrap();
    let deadline = Instant::now() + TIMEOUT;
    let worker = thread::spawn(move || {
        for frame in 0..COUNT {
            let data = pattern(frame);
            while let Err(error) = tx.try_submit(frame, &data) {
                assert!(matches!(error, SubmitError::Full { .. }));
                assert!(
                    Instant::now() < deadline,
                    "producer stalled on frame {frame}"
                );
                thread::yield_now();
            }
        }
        tx.dropped_full()
    });

    let mut last_sequence = None;
    for frame in 0..COUNT {
        let info = loop {
            if let Some(info) = rx.try_consume(|info, data| {
                assert_eq!(data, pattern(frame));
                info
            }) {
                break info;
            }
            assert!(
                Instant::now() < deadline,
                "consumer stalled on frame {frame}"
            );
            thread::yield_now();
        };
        assert_eq!(info.timestamp_ns, frame);
        assert!(last_sequence.is_none_or(|last| info.sequence > last));
        last_sequence = Some(info.sequence);
    }
    let dropped = worker.join().unwrap();
    assert_eq!(last_sequence, Some(COUNT - 1 + dropped));
    assert!(rx.try_consume(|_, _| ()).is_none());
}
