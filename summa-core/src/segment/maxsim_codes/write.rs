//! Encoding of documents and the files of a segment; the broker does neither.

use std::io::{self, Write};

use super::*;

/// Room to encode with; kept between documents.
#[derive(Default)]
pub(crate) struct EncodeBuffers {
    units: Vec<f32>,
    mean: Vec<f32>,
    codes: Vec<u8>,
}

impl Codec {
    /// Distance of neighbouring codes, in standard deviations, with the least
    /// error for normally distributed values. One bit keeps the sign alone.
    fn step(self) -> f32 {
        match self.bits {
            2 => 0.9957,
            4 => 0.3352,
            _ => 1.0,
        }
    }

    /// Appends the block of one document. `vectors` holds its vectors one
    /// after another; only their directions are kept, and a zero vector stays
    /// one.
    pub fn encode(self, vectors: &[f32], buffers: &mut EncodeBuffers, out: &mut Vec<u8>) {
        let dim = self.dim;
        let count = vectors.len() / dim;
        let EncodeBuffers { units, mean, codes } = buffers;
        units.clear();
        units.extend_from_slice(vectors);
        mean.clear();
        mean.resize(dim, 0.0);
        let mut directions = 0u32;
        for unit in units.chunks_exact_mut(dim) {
            let length = simd::dot_product_f32(unit, unit, dim).sqrt();
            if length <= f32::EPSILON {
                unit.fill(0.0);
                continue;
            }
            directions += 1;
            for (value, sum) in unit.iter_mut().zip(mean.iter_mut()) {
                *value /= length;
                *sum += *value;
            }
        }
        for value in mean.iter_mut() {
            let stored = (*value / directions.max(1) as f32 * MEAN_SCALE).round() as i8;
            out.push(stored.cast_unsigned());
            // Everything below refers to the mean as it will be read.
            *value = f32::from(stored) / MEAN_SCALE;
        }
        let mean_square = simd::dot_product_f32(mean, mean, dim);

        let factors = out.len();
        out.resize(factors + count * FACTOR_BYTES, 0);
        let middle = (1u32 << (self.bits - 1)) as f32;
        let highest = 2.0 * middle - 1.0;
        for (at, unit) in units.chunks_exact_mut(dim).enumerate() {
            let empty = unit.iter().all(|value| *value == 0.0);
            let mut square = 0.0;
            for (value, mean) in unit.iter_mut().zip(mean.iter()) {
                *value -= mean;
                square += *value * *value;
            }
            let step = self.step() * (square / dim as f32).sqrt().max(f32::MIN_POSITIVE);
            // Sums over the code measured from its middle.
            let (mut with_mean, mut with_itself) = (0.0, 0.0);
            codes.clear();
            for (rest, mean) in unit.iter().zip(mean.iter()) {
                let code = ((rest / step).floor() + middle).clamp(0.0, highest);
                codes.push(code as u8);
                let centred = code - self.half();
                with_mean += centred * mean;
                with_itself += centred * centred;
            }
            // The code becomes as long as what it stands for.
            let scale = (square / with_itself).sqrt();
            let length = (mean_square + scale * (2.0 * with_mean + scale * with_itself))
                .max(0.0)
                .sqrt();
            let direction = if empty || length <= f32::EPSILON {
                0.0
            } else {
                1.0 / length
            };
            let stored = (direction * DIRECTION_SCALE).round() as u16;
            let spread = simd::f32_to_f16(direction * scale);
            let factor = &mut out[factors + at * FACTOR_BYTES..][..FACTOR_BYTES];
            factor[..2].copy_from_slice(&stored.to_le_bytes());
            factor[2..].copy_from_slice(&spread.to_le_bytes());
            pack(codes, self.bits, out);
        }
    }
}

/// Codes of `bits` bits, the first in the lowest bits.
pub(super) fn pack(codes: &[u8], bits: u8, out: &mut Vec<u8>) {
    out.extend(codes.chunks(8 / usize::from(bits)).map(|codes| {
        let parts = codes.iter().zip((0u8..8).step_by(usize::from(bits)));
        parts.fold(0, |byte, (code, shift)| byte | code << shift)
    }));
}

fn write_header(codec: Codec, documents: usize, writer: &mut dyn Write) -> io::Result<()> {
    let documents =
        u32::try_from(documents).map_err(|_| invalid("too many documents with MaxSim codes"))?;
    for value in [MAGIC, codec.dim as u32, u32::from(codec.bits), documents] {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

/// The table row after `vectors` more vectors; `end` counts them.
fn write_entry(
    doc_id: u32,
    vectors: usize,
    end: &mut u32,
    writer: &mut dyn Write,
) -> io::Result<()> {
    *end = u32::try_from(vectors)
        .ok()
        .and_then(|vectors| end.checked_add(vectors))
        .ok_or_else(|| invalid("more than 2^32 vectors with MaxSim codes"))?;
    writer.write_all(&doc_id.to_le_bytes())?;
    writer.write_all(&end.to_le_bytes())
}

/// Encodes a new segment's vectors, sorted by document, and returns the bytes
/// written.
pub(crate) fn write_encoded(
    codec: Codec,
    vectors: &[f32],
    doc_ids: &[(u32, u16)],
    writer: &mut dyn Write,
) -> io::Result<u64> {
    let documents = || doc_ids.chunk_by(|a, b| a.0 == b.0);
    if doc_ids.len().checked_mul(codec.dim) != Some(vectors.len()) {
        return Err(invalid(format!(
            "{} values do not make {} vectors of dimension {}",
            vectors.len(),
            doc_ids.len(),
            codec.dim
        )));
    }
    let count = documents().count();
    write_header(codec, count, writer)?;
    let (mut buffers, mut block) = (EncodeBuffers::default(), Vec::new());
    let mut rest = vectors;
    for document in documents() {
        let (vectors, after) = rest.split_at(document.len() * codec.dim);
        rest = after;
        block.clear();
        codec.encode(vectors, &mut buffers, &mut block);
        writer.write_all(&block)?;
    }
    let mut end = 0;
    for document in documents() {
        write_entry(document[0].0, document.len(), &mut end, writer)?;
    }
    codec
        .payload_bytes(count, doc_ids.len())
        .and_then(|bytes| bytes.checked_add(count * ENTRY_BYTES))
        .map(|bytes| bytes as u64)
        .ok_or_else(|| invalid("MaxSim codes overflow usize"))
}

/// Copies the documents of `sources` that `place` gives a new ID, in order,
/// and returns the bytes written: none when no document is left.
#[cfg(feature = "native")]
pub(crate) async fn copy_documents(
    sources: &[&MaxSimCodes],
    place: impl Fn(usize, u32) -> Option<u32>,
    writer: &mut crate::segment::OffsetWriter,
    check: impl Fn() -> crate::Result<()>,
) -> crate::Result<u64> {
    use crate::segment::block_in_place_if_multithread;
    const COPY_BYTES: u64 = 8 * 1024 * 1024;
    const CHECK_EVERY: usize = 64 * 1024;

    let Some(codec) = sources.first().map(|source| source.codec) else {
        return Ok(0);
    };
    if sources.iter().any(|source| source.codec != codec) {
        return Err(crate::Error::Corruption(
            "segments of one MaxSim field differ in dimension or bits".into(),
        ));
    }
    let mut kept = 0;
    for (index, source) in sources.iter().enumerate() {
        for at in 0..source.num_docs() {
            if at.is_multiple_of(CHECK_EVERY) {
                check()?;
            }
            kept += usize::from(place(index, source.entry(at).0).is_some());
        }
    }
    if kept == 0 {
        return Ok(0);
    }
    let start = writer.offset();
    write_header(codec, kept, writer)?;
    for (index, source) in sources.iter().enumerate() {
        let mut run: Option<Range<u64>> = None;
        for at in 0..=source.num_docs() {
            let block = (at < source.num_docs())
                .then(|| source.document(at))
                .filter(|document| place(index, document.doc_id).is_some());
            if let (Some(run), Some(block)) = (&mut run, &block)
                && run.end == block.start
                && block.end - run.start <= COPY_BYTES
            {
                run.end = block.end;
                continue;
            }
            if let Some(run) = run.take() {
                check()?;
                let expected = run.end - run.start;
                let bytes = source.handle.read_bytes_range(run).await?;
                if bytes.len() as u64 != expected {
                    return Err(crate::Error::Corruption(
                        "truncated MaxSim codes while copying".into(),
                    ));
                }
                block_in_place_if_multithread(|| writer.write_all(bytes.as_slice()))?;
            }
            run = block.map(|block| block.start..block.end);
        }
    }
    let mut end = 0;
    for (index, source) in sources.iter().enumerate() {
        for at in 0..source.num_docs() {
            if at.is_multiple_of(CHECK_EVERY) {
                check()?;
            }
            let document = source.document(at);
            if let Some(doc_id) = place(index, document.doc_id) {
                write_entry(doc_id, document.count, &mut end, writer)?;
            }
        }
    }
    Ok(writer.offset() - start)
}
