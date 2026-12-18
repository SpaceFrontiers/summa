//! Advisory lazy-read cost. Shared only by slices of one immutable handle.
//! A different estimate may select a different I/O plan, never different hits.
use super::FileHandle;

#[derive(Debug, Default)]
pub(super) struct RangeCost {
    latency: Option<f64>,
    bytes_per_second: Option<f64>,
}

impl RangeCost {
    pub(super) fn observe(&mut self, bytes: usize, seconds: f64) {
        // Very fast completions are typically cache hits or below clock resolution.
        if bytes == 0 || !seconds.is_finite() || seconds < 0.0005 {
            return;
        }
        fn update(slot: &mut Option<f64>, sample: f64) {
            *slot = Some(slot.map_or(sample, |old| old * 0.75 + sample * 0.25));
        }
        if bytes <= 4096 {
            update(&mut self.latency, seconds);
        } else if bytes >= 65536 {
            let transfer = seconds - self.latency.unwrap_or_default();
            if transfer > 0.0005 {
                update(&mut self.bytes_per_second, bytes as f64 / transfer);
            }
        }
    }

    // Express one additional round trip in bytes at the observed throughput.
    pub(super) fn round_trip_bytes(&self) -> u64 {
        (self.latency.unwrap_or(0.002) * self.bytes_per_second.unwrap_or(4_096_000.0))
            .clamp(4096.0, 1024.0 * 1024.0) as u64
    }
}

impl FileHandle {
    pub(crate) fn round_trip_bytes(&self) -> u64 {
        match &self.inner {
            super::FileHandleInner::Lazy { cost, .. } => cost.lock().round_trip_bytes(),
            super::FileHandleInner::Inline { .. } => 0,
        }
    }

    /// Compare a bounded plan with one sequential read. Count dependent metadata
    /// rounds separately from concurrent batches. Err on the side of a scan.
    pub(crate) fn prefer_ranges(
        &self,
        bytes: u64,
        requests: usize,
        metadata_rounds: usize,
    ) -> bool {
        if self.is_sync() || requests > Self::MAX_BATCH_RANGES {
            return false;
        }
        let waves = metadata_rounds.saturating_add(requests.div_ceil(Self::MAX_BATCH_CONCURRENCY));
        let overhead = self
            .round_trip_bytes()
            .saturating_mul(waves.saturating_sub(1) as u64);
        bytes.saturating_add(overhead) < self.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slices_follow_the_same_network_and_ignore_cache_hits() {
        let file = FileHandle::lazy(2 << 20, std::sync::Arc::new(|_| unreachable!()));
        let list = file.slice(0..512 * 1024);
        let super::super::FileHandleInner::Lazy { cost, .. } = &file.inner else {
            unreachable!()
        };
        assert!(list.prefer_ranges(64 * 1024, 4, 2));
        assert!(!list.prefer_ranges(510 * 1024, 4, 2));
        cost.lock().observe(44, 0.15);
        cost.lock().observe(256 * 1024, 0.17);
        assert!(!list.prefer_ranges(64 * 1024, 4, 2));
        let high = list.round_trip_bytes();
        cost.lock().observe(44, 0.0);
        assert_eq!(high, list.round_trip_bytes());
        for _ in 0..32 {
            cost.lock().observe(44, 0.001);
            cost.lock().observe(256 * 1024, 0.2);
        }
        assert!(list.prefer_ranges(64 * 1024, 4, 2));
        assert!(!list.prefer_ranges(100, 33, 1));
    }
}
