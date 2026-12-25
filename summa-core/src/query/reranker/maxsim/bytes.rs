//! Dot products of one signed query vector with many stored byte vectors.
//!
//! The query is cut to signed bytes too, so 32 values are multiplied and
//! added at once and nothing is converted to floats. That is enough to find
//! the best stored vector; the caller scores that one exactly.

/// The query vector as `values / scale`, whole numbers of at most 127.
pub(super) struct ByteQuery {
    pub values: Vec<i8>,
    pub scale: f32,
    /// Of `values`, in the scale of the original ones.
    pub sum: f32,
}

impl ByteQuery {
    pub fn new(vector: &[f32]) -> Self {
        let largest = vector
            .iter()
            .fold(0.0f32, |largest, v| largest.max(v.abs()));
        let scale = if largest > 0.0 { largest / 127.0 } else { 1.0 };
        let values: Vec<i8> = vector.iter().map(|v| (v / scale).round() as i8).collect();
        let sum = values.iter().map(|&value| f32::from(value)).sum::<f32>() * scale;
        Self { values, scale, sum }
    }
}

/// The fastest implementation the processor has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kernel {
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Portable,
}

impl Kernel {
    /// Those this processor can run, best first.
    fn available() -> impl Iterator<Item = Self> {
        [
            #[cfg(target_arch = "x86_64")]
            (is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx2"))
            .then_some(Self::Avx512Vnni),
            #[cfg(target_arch = "x86_64")]
            (is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("avx2"))
                .then_some(Self::AvxVnni),
            #[cfg(target_arch = "x86_64")]
            is_x86_feature_detected!("avx2").then_some(Self::Avx2),
            Some(Self::Portable),
        ]
        .into_iter()
        .flatten()
    }

    pub fn resolve() -> Self {
        Self::available().next().unwrap_or(Self::Portable)
    }

    /// `out[i]` becomes the dot product of `query` and the `i`-th vector of
    /// `vectors`, which holds them one after another.
    #[inline]
    pub fn dots(self, query: &[i8], vectors: &[u8], out: &mut [i32]) {
        assert_eq!(
            Some(vectors.len()),
            query.len().checked_mul(out.len()),
            "stored vectors do not fit the query and the results"
        );
        match self {
            // SAFETY: `available` found the features, and the lengths fit.
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => unsafe { x86::dots_avx512_vnni(query, vectors, out) },
            #[cfg(target_arch = "x86_64")]
            Self::AvxVnni => unsafe { x86::dots_avx_vnni(query, vectors, out) },
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => unsafe { x86::dots_avx2(query, vectors, out) },
            Self::Portable => {
                if query.is_empty() {
                    return out.fill(0);
                }
                for (vector, out) in vectors.chunks_exact(query.len()).zip(out) {
                    *out = tail(query, vector);
                }
            }
        }
    }
}

#[inline]
fn tail(query: &[i8], vector: &[u8]) -> i32 {
    let products = query.iter().zip(vector);
    products.map(|(&q, &v)| i32::from(q) * i32::from(v)).sum()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// Vectors compared side by side: with fewer sums under way the
    /// processor waits for each addition.
    const BLOCK: usize = 8;
    const LANES: usize = 32;

    macro_rules! dots {
        ($dots:ident, $block:ident, $features:literal, $add:ident) => {
            /// # Safety
            /// The processor has the features, and `vectors` holds `out.len()`
            /// vectors of `query.len()` bytes.
            #[target_feature(enable = $features)]
            pub unsafe fn $dots(query: &[i8], vectors: &[u8], out: &mut [i32]) {
                let dim = query.len();
                let (blocks, rest) = out.as_chunks_mut::<BLOCK>();
                let mut at = vectors.as_ptr();
                for block in blocks {
                    // SAFETY: as the caller promises.
                    unsafe {
                        $block(query, at, block);
                        at = at.add(BLOCK * dim);
                    }
                }
                for one in rest {
                    // SAFETY: as above.
                    unsafe {
                        $block(query, at, std::array::from_mut(one));
                        at = at.add(dim);
                    }
                }
            }

            /// # Safety
            /// As above, for `N` vectors from `vectors` on.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn $block<const N: usize>(query: &[i8], vectors: *const u8, out: &mut [i32; N]) {
                let dim = query.len();
                let whole = dim - dim % LANES;
                let mut sums = [_mm256_setzero_si256(); N];
                for at in (0..whole).step_by(LANES) {
                    // SAFETY: `at + LANES <= dim`.
                    let q = unsafe { _mm256_loadu_si256(query.as_ptr().add(at).cast()) };
                    for (row, sum) in sums.iter_mut().enumerate() {
                        // SAFETY: the same bytes of the `row`-th vector.
                        let v = unsafe { _mm256_loadu_si256(vectors.add(row * dim + at).cast()) };
                        *sum = $add(*sum, v, q);
                    }
                }
                for (row, (out, sum)) in out.iter_mut().zip(sums).enumerate() {
                    *out = total(sum);
                    if whole < dim {
                        // SAFETY: the last `dim - whole` bytes of that vector.
                        let end = unsafe {
                            std::slice::from_raw_parts(vectors.add(row * dim + whole), dim - whole)
                        };
                        *out += super::tail(&query[whole..], end);
                    }
                }
            }
        };
    }

    dots!(
        dots_avx512_vnni,
        block_avx512_vnni,
        "avx2,avx512vl,avx512vnni",
        _mm256_dpbusd_epi32
    );
    dots!(
        dots_avx_vnni,
        block_avx_vnni,
        "avx2,avxvnni",
        _mm256_dpbusd_avx_epi32
    );
    dots!(dots_avx2, block_avx2, "avx2", add_products);

    /// What VNNI does in one instruction. `maddubs` would be shorter, but
    /// its 16-bit sums overflow.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn add_products(sum: __m256i, v: __m256i, q: __m256i) -> __m256i {
        let low = _mm256_madd_epi16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)),
            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q)),
        );
        let high = _mm256_madd_epi16(
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v)),
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q)),
        );
        _mm256_add_epi32(sum, _mm256_add_epi32(low, high))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn total(sum: __m256i) -> i32 {
        let four = _mm_add_epi32(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256::<1>(sum),
        );
        let two = _mm_add_epi32(four, _mm_unpackhi_epi64(four, four));
        _mm_cvtsi128_si32(_mm_add_epi32(two, _mm_shuffle_epi32::<1>(two)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_gives_the_plain_sums() {
        for dim in [1, 31, 32, 33, 128, 160, 1000] {
            for count in [0, 1, 7, 8, 9, 64, 67] {
                // With the extremes, whose pairs overflow 16 bits.
                let query = (0..dim)
                    .map(|at| match at % 5 {
                        0 | 1 => 127,
                        2 => -127,
                        _ => (at * 37 % 255) as i8,
                    })
                    .collect::<Vec<i8>>();
                let vectors = (0..dim * count)
                    .map(|at| if at % 7 < 4 { 255 } else { (at * 31) as u8 })
                    .collect::<Vec<_>>();
                let expected = vectors
                    .chunks_exact(dim)
                    .map(|vector| tail(&query, vector))
                    .collect::<Vec<_>>();
                for kernel in Kernel::available() {
                    let mut out = vec![0; count];
                    kernel.dots(&query, &vectors, &mut out);
                    assert_eq!(out, expected, "{kernel:?}, {count} of {dim}");
                }
            }
        }
    }

    #[test]
    fn a_query_keeps_its_direction_in_bytes() {
        let query = ByteQuery::new(&[0.5, -0.25, 0.0, 0.125]);
        assert_eq!(query.values, [127, -64, 0, 32]);
        assert_eq!(query.sum, 95.0 * query.scale);
        assert_eq!(ByteQuery::new(&[0.0; 3]).values, [0; 3]);
    }
}
