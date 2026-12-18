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

/// Return frequencies at the supplied sorted, unique document IDs. A missing
/// frequency is a membership miss. A missing vector requests the full reader.
pub(super) async fn probe(
    file: &FileHandle,
    df: u32,
    candidates: &[u32],
    integrity: &super::reader::PostingIntegrity,
) -> io::Result<Option<Vec<Option<u32>>>> {
    let len = file.len();
    if len < MIN_EXTENT_BYTES {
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

    let l1_range = footer.l1_start() as u64..footer.l1_end() as u64;
    let budget = (len / 4).min(MAX_PROBE_BYTES);
    let Some(budget) = budget.checked_sub(FOOTER_SIZE as u64 + l1_range.end - l1_range.start)
    else {
        return Ok(None);
    };
    let l1 = super::GroupWords::borrowed(file.read_bytes_range(l1_range).await?);

    let mut groups = Vec::new();
    let mut directories = ReadPlan::default();
    let mut row = 0;
    while row < candidates.len() {
        let group_index = l1
            .words()
            .partition_point(|word| u32::from_le_bytes(*word) < candidates[row]);
        let Some(last) = l1.get(group_index) else {
            break;
        };
        let end = row + candidates[row..].partition_point(|&doc| doc <= last);
        if end == row || last == TERMINATED {
            return Err(invalid("invalid selected posting L1 boundary"));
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
        row = end;
    }
    if !directories.fits(budget) {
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
            let (first, last, start, _) = read_l0(directory, local);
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
            if matched_start < matched_end {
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
                });
            }
            row = matched_end;
        }
    }
    if !payloads.fits(budget - directories.bytes) {
        return Ok(None);
    }
    let payload_bytes = file.read_bytes_ranges(&payloads.ranges).await?;
    let mut frequencies = vec![None; candidates.len()];
    let mut block_docs = Vec::with_capacity(BLOCK_SIZE);
    let mut block_tfs = Vec::with_capacity(BLOCK_SIZE);
    for block in blocks {
        let bytes = payloads.slice(&payload_bytes, block.payload.clone());
        block
            .decode(bytes, &mut block_docs, &mut block_tfs)
            .inspect_err(|_| {
                integrity.record(block.index);
            })?;
        for row in block.rows {
            if let Ok(position) = block_docs.binary_search(&candidates[row]) {
                frequencies[row] = Some(block_tfs[position]);
            }
        }
    }
    Ok(Some(frequencies))
}
