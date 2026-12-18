//! Candidate-addressed lazy position streams. Keep the original directory
//! and logical cursors so short interior blocks from merges remain addressable.
use super::*;
use crate::directories::FileHandle;
use std::ops::Range;
use std::sync::Arc;

#[derive(Debug)]
pub(super) struct Selected {
    pub(super) payload_len: usize,
    ranges: Vec<(usize, OwnedBytes)>,
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid candidate position span",
    )
}

impl PositionStream {
    pub(super) fn payload(&self, start: usize, end: usize) -> Option<&[u8]> {
        let Some(selected) = &self.selected else {
            return self.bytes.as_slice().get(start..end);
        };
        if start == end {
            return Some(&[]);
        }
        let i = selected
            .ranges
            .partition_point(|(offset, _)| *offset <= start);
        let (base, bytes) = selected.ranges.get(i.checked_sub(1)?)?;
        bytes.as_slice().get(start - base..end - base)
    }
}

impl TermPositions {
    /// A None decision requests the ordinary stream. Never interpret a failed
    /// directory, range read or decode as a negative phrase match.
    pub(crate) async fn selected(
        file: &FileHandle,
        spans: &[(u64, u32)],
    ) -> io::Result<Option<Self>> {
        if spans.is_empty() || file.len() < 128 * 1024 || !file.prefer_ranges(0, 1, 2) {
            return Ok(None);
        }
        let len = usize::try_from(file.len()).map_err(|_| invalid())?;
        let tail = file
            .read_bytes_range(file.len() - FOOTER as u64..file.len())
            .await?;
        let (blocks, offset, total) = PositionStream::parse_layout_tail(&tail, len)?;
        let metadata = len - offset;
        if metadata > 32 << 20 || !file.prefer_ranges(metadata as u64, 1, 2) {
            return Ok(None);
        }
        let bytes = file.read_bytes_range(offset as u64..file.len()).await?;
        let mut stream = PositionStream::from_layout(bytes, blocks, 0, total);
        stream.selected = Some(Arc::new(Selected {
            payload_len: offset,
            ranges: Vec::new(),
        }));
        let mut ranges: Vec<Range<u64>> = Vec::new();
        let gap = file.round_trip_bytes().min(32 * 1024);
        for &(cursor, tf) in spans {
            let end = cursor.checked_add(u64::from(tf)).ok_or_else(invalid)?;
            if tf == 0 || end > total {
                return Err(invalid());
            }
            let (first, _) = stream.locate_value(cursor, None).ok_or_else(invalid)?;
            let (last, _) = stream.locate_value(end - 1, None).ok_or_else(invalid)?;
            let (a, _, _) = stream.block_range(first).ok_or_else(invalid)?;
            let (_, b, _) = stream.block_range(last).ok_or_else(invalid)?;
            if a > b {
                return Err(invalid());
            }
            if a == b {
                continue;
            }
            let next = a as u64..b as u64;
            if let Some(prev) = ranges.last_mut()
                && next.start <= prev.end.saturating_add(gap)
            {
                if next.start < prev.start {
                    return Err(invalid());
                }
                prev.end = prev.end.max(next.end);
            } else {
                ranges.push(next);
            }
        }
        let size: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        if size > FileHandle::MAX_BATCH_BYTES as u64
            || !file.prefer_ranges(metadata as u64 + size, ranges.len(), 2)
        {
            return Ok(None);
        }
        let payloads = file.read_bytes_ranges(&ranges).await?;
        let selected = Arc::get_mut(stream.selected.as_mut().unwrap()).unwrap();
        selected.ranges = ranges
            .into_iter()
            .zip(payloads)
            .map(|(range, bytes)| (range.start as usize, bytes))
            .collect();
        Ok(Some(Self(stream)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[tokio::test]
    async fn reads_only_candidate_blocks_across_short_merged_blocks() {
        for compact in [false, true] {
            let encode = |len| {
                let mut out = Vec::new();
                let mut enc = PositionStreamEncoder::new(&mut out);
                if compact {
                    enc = enc.with_compact_directory();
                }
                enc.push_values(&vec![5; len]).unwrap();
                enc.finish().unwrap();
                out
            };
            let mut bytes = Vec::new();
            PositionStream::concatenate_streaming(
                &[&encode(131_077), &encode(131_093)],
                &mut bytes,
            )
            .unwrap();
            let size = bytes.len();
            let read = Arc::new(AtomicUsize::default());
            let count = read.clone();
            let file = FileHandle::lazy(
                size as u64,
                Arc::new(move |range| {
                    let part = bytes[range.start as usize..range.end as usize].to_vec();
                    count.fetch_add(part.len(), Ordering::Relaxed);
                    Box::pin(async move { Ok(OwnedBytes::new(part)) })
                }),
            );
            let spans = [(0, 1), (131_071, 11), (262_169, 1)];
            let selected = TermPositions::selected(&file, &spans)
                .await
                .unwrap()
                .unwrap();
            for (cursor, tf) in spans {
                assert_eq!(
                    selected.positions(cursor, tf).unwrap(),
                    (1..=tf).map(|i| i * 5).collect::<Vec<_>>()
                );
            }
            assert!(read.load(Ordering::Relaxed) < size / 4);
            assert!(
                TermPositions::selected(&file, &[(262_170, 1)])
                    .await
                    .is_err()
            );
        }
    }
}
