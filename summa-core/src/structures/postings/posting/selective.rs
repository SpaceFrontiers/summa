//! Block membership probes over an immutable, interleaved BPL2 extent.

use super::{BLOCK_SIZE, BlockPostingList, FOOTER_SIZE, Footer, L0_SIZE, L1_INTERVAL, read_l0};
use crate::directories::{FileHandle, OwnedBytes};
use crate::structures::TERMINATED;
use std::{io, ops::Range};

const MIN_EXTENT_BYTES: u64 = 16 * 1024;
const MAX_PROBE_BYTES: u64 = 512 * 1024;
const MAX_RANGES: usize = 16;
const DIRECTORY_GAP: u64 = (L1_INTERVAL * L0_SIZE) as u64;
const PAYLOAD_GAP: u64 = 1024;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// The two batches have independent request caps, with one shared byte budget
/// including the footer and L1. All ranges are relative to the term extent.
#[derive(Default)]
struct ReadPlan {
    ranges: Vec<Range<u64>>,
    bytes: u64,
}

impl ReadPlan {
    fn add(&mut self, range: Range<u64>, max_gap: u64) {
        if let Some(last) = self.ranges.last_mut()
            && range.start <= last.end + max_gap
        {
            let end = last.end.max(range.end);
            self.bytes += end - last.end;
            last.end = end;
        } else {
            self.bytes += range.end - range.start;
            self.ranges.push(range);
        }
    }

    fn fits(&self, bytes: u64) -> bool {
        self.ranges.len() <= MAX_RANGES && self.bytes <= bytes
    }

    fn slice<'a>(&self, buffers: &'a [OwnedBytes], range: Range<u64>) -> &'a [u8] {
        let index = self.ranges.partition_point(|r| r.end <= range.start);
        let start = self.ranges[index].start;
        &buffers[index].as_slice()[(range.start - start) as usize..(range.end - start) as usize]
    }
}

struct Group {
    blocks: Range<usize>,
    rows: Range<usize>,
    previous_last: Option<u32>,
    last: u32,
}

impl Group {
    fn directory_range(&self, footer: &Footer) -> Range<u64> {
        let start = footer.l0_start() + self.blocks.start * L0_SIZE;
        // One extra entry supplies the last block's payload end.
        let end = footer.l0_start() + (self.blocks.end + 1).min(footer.l0_count) * L0_SIZE;
        start as u64..end as u64
    }
}

struct SelectedBlock {
    index: usize,
    first: u32,
    last: u32,
    payload: Range<u64>,
    rows: Range<usize>,
    whole: bool,
}

impl SelectedBlock {
    fn decode(
        &self,
        payload: &[u8],
        block_docs: &mut Vec<u32>,
        block_tfs: &mut Vec<u32>,
    ) -> io::Result<()> {
        let count = super::validation::validate_block(payload, self.first, self.last)?;
        let header = payload[..8].try_into().unwrap();
        let payload = &payload[8..];
        let tf_start =
            BlockPostingList::decode_doc_payload(self.last, header, payload, block_docs)?;
        if !super::verify_block_docs(block_docs, self.first, self.last, None, None) {
            return Err(invalid(
                "decoded posting documents disagree with the selected directory",
            ));
        }
        block_tfs.resize(count, 0);
        BlockPostingList::decode_tf_payload(header, &payload[tf_start..], block_tfs);
        Ok(())
    }
}

/// Return sorted matches at the supplied document IDs plus every posting
/// in blocks that may compete independently. None requests a full read.
pub(super) async fn probe(
    file: &FileHandle,
    df: u32,
    candidates: &[u32],
    competitive: Option<&(dyn Fn(u32, u32) -> bool + Sync)>,
    integrity: &super::reader::PostingIntegrity,
) -> io::Result<Option<Vec<(u32, u32)>>> {
    let len = file.len();
    if len < MIN_EXTENT_BYTES || !file.prefer_ranges(0, 1, 3) {
        return Ok(None);
    }
    let file_len =
        usize::try_from(len).map_err(|_| invalid("posting extent exceeds address space"))?;
    let footer_bytes = file.read_bytes_range(len - FOOTER_SIZE as u64..len).await?;
    let footer = Footer::parse_tail(footer_bytes.as_slice(), file_len)?;
    if footer.doc_count != df
        || footer.l1_count != footer.l0_count.div_ceil(L1_INTERVAL)
        || footer.doc_count as usize > footer.l0_count.saturating_mul(BLOCK_SIZE)
        || (footer.doc_count as usize) < footer.l0_count
    {
        return Err(invalid(
            "posting footer counts disagree with the term dictionary or directory",
        ));
    }
    if footer.compact_headers {
        return Ok(None);
    }

    let ranked = competitive.is_some();
    if ranked && !footer.l1_bounds {
        return Ok(None);
    }
    let l1_end = if ranked {
        footer.l1_bounds_end()
    } else {
        footer.l1_end()
    };
    let l1_range = footer.l1_start() as u64..l1_end as u64;
    let metadata = FOOTER_SIZE as u64 + (l1_range.end - l1_range.start);
    let Some(budget) = (len / 4).min(MAX_PROBE_BYTES).checked_sub(metadata) else {
        return Ok(None);
    };
    let raw = file.read_bytes_range(l1_range).await?;
    let split = footer.l1_end() - footer.l1_start();
    let l1 = super::GroupWords::borrowed(raw.slice(0..split));
    let may_win = |word| {
        competitive.is_some_and(|predicate| {
            let (tf, len) = super::unpack_bounds(word);
            let tf = if tf == u16::MAX as u32 {
                tf.max(footer.max_tf)
            } else {
                tf
            };
            predicate(tf, len)
        })
    };
    let mut groups = Vec::new();
    let mut directories = ReadPlan::default();
    let mut row = 0;
    let mut group_index = 0;
    while group_index < footer.l1_count {
        if !ranked {
            let Some(&doc) = candidates.get(row) else {
                break;
            };
            group_index = l1
                .words()
                .partition_point(|word| u32::from_le_bytes(*word) < doc);
        }
        let Some(last) = l1.get(group_index) else {
            break;
        };
        let end = row + candidates[row..].partition_point(|&doc| doc <= last);
        if last == TERMINATED || (group_index > 0 && l1.get(group_index - 1) >= Some(last)) {
            return Err(invalid("invalid selected posting L1 boundary"));
        }
        if end == row {
            if !ranked {
                return Err(invalid("invalid posting L1 order"));
            }
            let pos = split + group_index * 4;
            if !may_win(u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap())) {
                group_index += 1;
                continue;
            }
        }
        if groups.len() >= 512 {
            return Ok(None);
        }
        let first_block = group_index * L1_INTERVAL;
        let group = Group {
            blocks: first_block..(first_block + L1_INTERVAL).min(footer.l0_count),
            rows: row..end,
            previous_last: group_index.checked_sub(1).and_then(|i| l1.get(i)),
            last,
        };
        directories.add(group.directory_range(&footer), DIRECTORY_GAP);
        groups.push(group);
        group_index += 1;
        row = end;
    }
    if !directories.fits(budget)
        || !file.prefer_ranges(metadata + directories.bytes, directories.ranges.len(), 3)
    {
        return Ok(None);
    }
    let directory_bytes = file.read_bytes_ranges(&directories.ranges).await?;
    let mut blocks = Vec::new();
    let mut payloads = ReadPlan::default();
    for group in groups {
        let directory = directories.slice(&directory_bytes, group.directory_range(&footer));
        let mut previous_last = group.previous_last;
        let mut row = group.rows.start;
        for (local, index) in group.blocks.clone().enumerate() {
            let (first, last, start, word) = read_l0(directory, local);
            let end = if index + 1 == footer.l0_count {
                footer.stream_len as u64
            } else {
                u64::from(read_l0(directory, local + 1).2)
            };
            let start = u64::from(start);
            if (index == 0 && start != 0)
                || previous_last.is_some_and(|previous| first <= previous)
                || first > last
                || last == TERMINATED
                || end < start + 8
                || end > footer.stream_len as u64
                || (index + 1 == group.blocks.end && last != group.last)
            {
                return Err(invalid("invalid selected posting directory"));
            }
            previous_last = Some(last);
            let rows = &candidates[row..group.rows.end];
            let matched_start = row + rows.partition_point(|&doc| doc < first);
            let matched_end = row + rows.partition_point(|&doc| doc <= last);
            let whole = may_win(word);
            if whole || matched_start < matched_end {
                if blocks.len() >= 512 {
                    return Ok(None);
                }
                let payload = start..end;
                if blocks
                    .last()
                    .is_some_and(|prior: &SelectedBlock| prior.payload.end > start)
                {
                    return Err(invalid("overlapping selected posting blocks"));
                }
                payloads.add(payload.clone(), PAYLOAD_GAP);
                blocks.push(SelectedBlock {
                    index,
                    first,
                    last,
                    payload,
                    rows: matched_start..matched_end,
                    whole,
                });
            }
            row = matched_end;
        }
    }
    if !payloads.fits(budget - directories.bytes)
        || !file.prefer_ranges(
            metadata + directories.bytes + payloads.bytes,
            payloads.ranges.len(),
            2 + directories
                .ranges
                .len()
                .div_ceil(FileHandle::MAX_BATCH_CONCURRENCY),
        )
    {
        return Ok(None);
    }
    let payload_bytes = file.read_bytes_ranges(&payloads.ranges).await?;
    let mut frequencies = Vec::with_capacity(candidates.len());
    let mut block_docs = Vec::with_capacity(BLOCK_SIZE);
    let mut block_tfs = Vec::with_capacity(BLOCK_SIZE);
    for block in blocks {
        let bytes = payloads.slice(&payload_bytes, block.payload.clone());
        block
            .decode(bytes, &mut block_docs, &mut block_tfs)
            .inspect_err(|_| {
                integrity.record(block.index);
            })?;
        if block.whole {
            frequencies.extend(block_docs.iter().copied().zip(block_tfs.iter().copied()));
            continue;
        }
        for row in block.rows {
            if let Ok(position) = block_docs.binary_search(&candidates[row]) {
                frequencies.push((candidates[row], block_tfs[position]));
            }
        }
    }
    Ok(Some(frequencies))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    #[tokio::test]
    async fn independent_competitive_block_survives_without_a_short_list_match() {
        let mut list = crate::structures::PostingList::new();
        let special = 128 * 100;
        for doc in 0..50_000 {
            list.push(doc, if doc == special { 7 } else { 1 });
        }
        let mut bytes = Vec::new();
        BlockPostingList::from_posting_list(&list)
            .unwrap()
            .serialize(&mut bytes)
            .unwrap();
        let file = FileHandle::lazy(
            bytes.len() as u64,
            Arc::new(move |range| {
                let bytes = bytes[range.start as usize..range.end as usize].to_vec();
                Box::pin(async move { Ok(OwnedBytes::new(bytes)) })
            }),
        );
        let rows = probe(
            &file,
            50_000,
            &[3, 20_000],
            Some(&|tf, _| tf >= 7),
            &Default::default(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(rows.len(), 2 + BLOCK_SIZE);
        assert_eq!(rows[0], (3, 1));
        assert_eq!(rows[1], (special, 7));
        assert_eq!(rows.last(), Some(&(20_000, 1)));
    }
}
