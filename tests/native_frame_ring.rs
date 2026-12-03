//! Acceptance tests for `sphere_core::frame_ring` and its safe public API.
//!
//! Every scenario uses only `channel`, `Producer::try_push`, and
//! `Consumer::try_pop`; the ring's internals are never reached.

use sphere_core::frame_ring::{channel, InvalidCapacity, Producer};
use std::thread;
use std::time::{Duration, Instant};

/// Descriptor shaped like a captured frame: identity fields must arrive intact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Desc {
    seq: u32,
    camera: u8,
    ts_ns: u64,
    width: u16,
    height: u16,
    buf_id: u32,
}

fn desc(seq: u32, camera: u8) -> Desc {
    Desc {
        seq,
        camera,
        ts_ns: 1_000_000 + u64::from(seq) * 37,
        width: 1920,
        height: 1080,
        buf_id: 7 * seq + u32::from(camera),
    }
}

#[test]
fn rejects_zero_nonpower_and_unrepresentable_capacities() {
    for cap in [0usize, 3, 5, 6, 7, 9, 100, 1000] {
        let err = channel::<Desc>(cap).err().expect("must be rejected");
        assert_eq!(err, InvalidCapacity(cap));
        assert!(err.to_string().contains(&cap.to_string()));
    }

    let huge = usize::MAX / 2 + 1;
    assert_eq!(channel::<Desc>(huge).err(), Some(InvalidCapacity(huge)));
    assert!(channel::<[u64; 4]>(1 << (usize::BITS - 1)).is_err());
    assert_eq!(channel::<()>(1).err(), Some(InvalidCapacity(1)));
}

#[test]
fn capacity_one_holds_exactly_one_entry() {
    let (mut tx, mut rx) = channel::<Desc>(1).unwrap();
    assert_eq!(rx.try_pop(), None);

    assert_eq!(tx.try_push(desc(1, 0)), Ok(()));
    assert_eq!(tx.try_push(desc(2, 0)), Err(desc(2, 0)));

    assert_eq!(rx.try_pop(), Some(desc(1, 0)));
    assert_eq!(rx.try_pop(), None);

    for seq in 2..6 {
        assert_eq!(tx.try_push(desc(seq, 0)), Ok(()));
        assert_eq!(rx.try_pop(), Some(desc(seq, 0)));
        assert_eq!(rx.try_pop(), None);
    }
}

#[test]
fn saturation_returns_submission_and_preserves_prior_entries() {
    const CAP: usize = 4;
    let (mut tx, mut rx) = channel::<Desc>(CAP).unwrap();

    for seq in 0..CAP as u32 {
        assert_eq!(tx.try_push(desc(seq, 1)), Ok(()));
    }
    for attempt in 0..8u32 {
        let rejected = desc(100 + attempt, 1);
        assert_eq!(tx.try_push(rejected), Err(rejected));
        assert_eq!(
            tx.try_push(desc(200 + attempt, 1)),
            Err(desc(200 + attempt, 1))
        );
    }

    for seq in 0..CAP as u32 {
        assert_eq!(
            rx.try_pop(),
            Some(desc(seq, 1)),
            "queued entry {seq} changed"
        );
    }
    assert_eq!(rx.try_pop(), None);
}

#[test]
fn repeated_wrap_keeps_fifo_and_exact_descriptor_fields() {
    const CAP: usize = 8;
    let (mut tx, mut rx) = channel::<Desc>(CAP).unwrap();

    for base in (0..200).step_by(CAP) {
        let batch = base..base + CAP as u32;
        for seq in batch.clone() {
            assert_eq!(tx.try_push(desc(seq, 3)), Ok(()));
        }
        let rejected = desc(batch.end, 3);
        assert_eq!(tx.try_push(rejected), Err(rejected));
        for seq in batch {
            assert_eq!(rx.try_pop(), Some(desc(seq, 3)), "out of order at {seq}");
        }
        assert_eq!(rx.try_pop(), None);
    }

    assert_eq!(tx.try_push(desc(200, 3)), Ok(()));
    assert_eq!(rx.try_pop(), Some(desc(200, 3)));
    assert_eq!(rx.try_pop(), None);
}

fn publish_frames(mut tx: Producer<Desc>, count: u32, camera: u8, deadline: Instant) {
    for seq in 0..count {
        while tx.try_push(desc(seq, camera)).is_err() {
            assert!(
                Instant::now() < deadline,
                "camera {camera} stuck publishing {seq}/{count}"
            );
            thread::yield_now();
        }
    }
}

#[test]
fn two_parallel_producers_keep_channels_isolated() {
    const N: u32 = 512;
    let deadline = Instant::now() + Duration::from_secs(15);
    let (tx_left, mut rx_left) = channel::<Desc>(32).unwrap();
    let (tx_right, mut rx_right) = channel::<Desc>(16).unwrap();

    let left = thread::spawn(move || publish_frames(tx_left, N, 1, deadline));
    let right = thread::spawn(move || publish_frames(tx_right, N, 2, deadline));
    let (mut want_left, mut want_right) = (0, 0);
    while want_left < N || want_right < N {
        if want_left < N {
            if let Some(got) = rx_left.try_pop() {
                assert_eq!(got, desc(want_left, 1), "left channel out of order");
                want_left += 1;
            }
        }
        if want_right < N {
            if let Some(got) = rx_right.try_pop() {
                assert_eq!(got, desc(want_right, 2), "right channel out of order");
                want_right += 1;
            }
        }
        assert!(
            Instant::now() < deadline,
            "camera channels stalled at {want_left}/{want_right}"
        );
        thread::yield_now();
    }

    left.join().unwrap();
    right.join().unwrap();
    assert_eq!(rx_left.try_pop(), None);
    assert_eq!(rx_right.try_pop(), None);
}

#[test]
fn concurrent_producer_and_consumer_preserve_every_entry() {
    const N: u32 = 20_000;
    let deadline = Instant::now() + Duration::from_secs(15);
    let (tx, mut rx) = channel::<Desc>(4).unwrap();
    let producer = thread::spawn(move || publish_frames(tx, N, 9, deadline));

    for seq in 0..N {
        let got = loop {
            if let Some(value) = rx.try_pop() {
                break value;
            }
            assert!(Instant::now() < deadline, "consumer stalled at {seq}/{N}");
            thread::yield_now();
        };
        assert_eq!(got, desc(seq, 9), "sequence broken at {seq}");
    }

    producer.join().unwrap();
    assert_eq!(rx.try_pop(), None);
}
