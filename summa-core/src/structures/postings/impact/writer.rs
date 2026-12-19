use super::super::write_vint;
use super::*;
use crate::compression::{CompressionLevel, compress};
use std::cmp::Reverse;

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
struct Entry {
    impact: Reverse<u32>,
    tf: u32,
    len: u16,
    doc: u32,
}

struct Encoder {
    index: Vec<u8>,
    masks: Vec<u8>,
    payload: Vec<u8>,
    raw: Vec<u8>,
}

impl Encoder {
    fn page(&mut self, mut rows: &[Entry]) -> Result<()> {
        let best = rows[0];
        let mut last = 0;
        let mut lengths = 0;
        self.raw.clear();
        while let Some(row) = rows.first() {
            lengths |= length_bit(row.len);
            let count = rows.partition_point(|r| (r.tf, r.len) == (row.tf, row.len));
            write_vint(&mut self.raw, u64::from(row.tf))?;
            write_vint(&mut self.raw, u64::from(row.len))?;
            write_vint(&mut self.raw, count as u64)?;
            let mut prev = 0;
            for r in &rows[..count] {
                write_vint(&mut self.raw, u64::from(r.doc - prev))?;
                prev = r.doc;
            }
            last = last.max(prev);
            rows = &rows[count..];
        }
        if self.index.len() / ENTRY < PREFIX / BLOCK {
            self.masks.extend_from_slice(&lengths.to_le_bytes());
        }
        let start = self.payload.len();
        let compressed = compress(&self.raw, CompressionLevel::FAST)?;
        let packed = compressed.len() < self.raw.len();
        self.payload.push(u8::from(packed));
        self.payload
            .extend_from_slice(if packed { &compressed } else { &self.raw });
        let end = u32::try_from(self.payload.len()).map_err(|_| invalid())?;
        for word in [end, last, best.tf, u32::from(best.len)] {
            self.index.extend_from_slice(&word.to_le_bytes());
        }
        self.index
            .extend_from_slice(&checksum(&self.payload[start..]));
        Ok(())
    }
}

pub(crate) fn encode(
    list: &BlockPostingList,
    docs: u32,
    length: impl Fn(u32) -> u32,
    score: impl Fn(u32, u16) -> f32,
) -> Result<Vec<u8>> {
    let df = list.doc_count();
    let header = directory_size(df)?;
    let mut enc = Encoder {
        index: Vec::with_capacity(header),
        masks: Vec::with_capacity(8 * prefix_pages(df)),
        payload: vec![0; header],
        raw: Vec::with_capacity(MAX_BODY),
    };
    // Retain a bounded high-impact prefix, then stream all other rows in
    // document order on a second pass. No per-document membership bitmap.
    let mut rows = Vec::with_capacity((df as usize).min(2 * PREFIX));
    let visit = |add: &mut dyn FnMut(Entry) -> Result<()>| -> Result<()> {
        let mut it = list.iterator();
        let mut prev = None;
        for _ in 0..df {
            let (doc, tf) = (it.doc(), it.term_freq());
            if doc >= docs || prev.is_some_and(|d| d >= doc) || tf == 0 {
                return Err(invalid());
            }
            let len = u16::try_from(length(doc)).map_err(|_| invalid())?;
            let value = score(tf, len);
            if !value.is_finite() || value < 0. {
                return Err(invalid());
            }
            add(Entry {
                impact: Reverse(value.to_bits()),
                doc,
                tf,
                len,
            })?;
            prev = Some(doc);
            it.advance();
        }
        if it.doc() != super::super::TERMINATED {
            return Err(invalid());
        }
        Ok(())
    };
    visit(&mut |r| {
        rows.push(r);
        if rows.len() == 2 * PREFIX {
            rows.select_nth_unstable(PREFIX);
            rows.truncate(PREFIX);
        }
        Ok(())
    })?;
    if rows.len() > PREFIX {
        rows.select_nth_unstable(PREFIX);
        rows.truncate(PREFIX);
    }
    rows.sort_unstable();
    for page in rows.chunks(BLOCK) {
        enc.page(page)?;
    }
    if df as usize > PREFIX {
        let cutoff = *rows.last().unwrap();
        rows.clear();
        visit(&mut |r| {
            if r > cutoff {
                rows.push(r);
                if rows.len() == BLOCK {
                    rows.sort_unstable();
                    enc.page(&rows)?;
                    rows.clear();
                }
            }
            Ok(())
        })?;
        if !rows.is_empty() {
            rows.sort_unstable();
            enc.page(&rows)?;
        }
    }
    enc.index.extend_from_slice(&enc.masks);
    if enc.index.len() + HEADER != header {
        return Err(invalid());
    }
    let mut dst = &mut enc.payload[..header];
    use std::io::Write;
    dst.write_all(b"IMP2")?;
    for word in [df, docs, PREFIX as u32] {
        dst.write_all(&word.to_le_bytes())?;
    }
    dst.write_all(&checksum(&enc.index))?;
    dst.write_all(&enc.index)?;
    Ok(enc.payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structures::PostingList;

    #[test]
    fn prefix_masks_cover_mixed_lengths_and_reject_damage() -> Result<()> {
        let count = BLOCK as u32 + 11;
        let mut original = PostingList::with_capacity(count as usize);
        for doc in 0..count {
            original.push(doc, 1);
        }
        let blocks = BlockPostingList::from_posting_list(&original)?;
        let length = |d: u32| [0, 1, 62, 63, 64, 65535][d as usize % 6];
        let mut data = encode(&blocks, count, length, |_, _| 1.)?;
        assert_eq!(&data[..4], b"IMP2");
        let mut seen = 0;
        visit(&data, count, count, |r| {
            assert_eq!(u32::from(r.len), length(r.doc));
            seen += 1;
            Ok(())
        })?;
        assert_eq!(seen, count);
        let masks = HEADER + 2 * ENTRY;
        assert_eq!(
            u64::from_le_bytes(data[masks..masks + 8].try_into().unwrap()),
            3 | 3 << 62
        );
        let header = masks + 16;
        for index in [3, masks, header - 1] {
            data[index] ^= 8;
            assert!(visit(&data, count, count, |_| Ok(())).is_err());
            data[index] ^= 8;
        }
        // The IMP1 representation has the same page payloads with
        // offsets relative to the shorter directory.
        let mut legacy = data.clone();
        legacy[3] = b'1';
        legacy.drain(masks..header);
        for page in legacy[HEADER..masks].chunks_exact_mut(ENTRY) {
            let end = u32::from_le_bytes(page[..4].try_into().unwrap()) - 16;
            page[..4].copy_from_slice(&end.to_le_bytes());
        }
        let hash = checksum(&legacy[HEADER..masks]);
        legacy[16..HEADER].copy_from_slice(&hash);
        let mut next = 0;
        visit(&legacy, count, count, |r| {
            assert_eq!((r.doc, r.tf, u32::from(r.len)), (next, 1, length(next)));
            next += 1;
            Ok(())
        })?;
        assert_eq!(next, count);

        // Even a recomputed directory checksum cannot legitimize a
        // mask that disagrees with the decoded page.
        data[masks] ^= 2;
        let hash = checksum(&data[HEADER..header]);
        data[16..HEADER].copy_from_slice(&hash);
        assert!(visit(&data, count, count, |_| Ok(())).is_err());
        Ok(())
    }

    #[test]
    fn residual_pages_recover_tf_and_position_order_across_the_prefix_boundary() -> Result<()> {
        let count = (PREFIX + BLOCK + 13) as u32;
        let mut original = PostingList::with_capacity(count as usize);
        for doc in 0..count {
            original.push(doc, 1 + doc % 3);
        }
        let blocks = BlockPostingList::from_posting_list_with(&original, true, None)?;
        let encoded = encode(&blocks, count, |d| 10 + d % 17, |tf, _| tf as f32)?;
        let mut next = 0;
        visit(&encoded, count, count, |r| {
            assert_eq!(
                (r.doc, r.tf, r.len),
                (next, 1 + next % 3, (10 + next % 17) as u16)
            );
            next += 1;
            Ok(())
        })?;
        assert_eq!(next, count);
        let mut damaged = encoded;
        *damaged.last_mut().unwrap() ^= 1;
        assert!(visit(&damaged, count, count, |_| Ok(())).is_err());
        Ok(())
    }
}
