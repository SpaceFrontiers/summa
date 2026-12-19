# Posting block codecs

Reference for the on-disk text posting format written and read by
`BlockPostingList` (`summa-core/src/structures/postings/posting.rs`) and its
submodules (`posting/{validation,reader,impacts,compact}.rs`).

## Status

Implemented and retained:

- Four per-block codecs, `Rounded`, `Packed`, `Pfor`, `Simd4x` (opt-in),
  sharing one container and copy-through merges, plus `RoundedBitmap`
  (default): `Rounded` with [bitmap document arrays](bitmap-posting-blocks.md)
  for blocks denser than about one ID in four.
- Extended `BPL2` footer with flags 1/2/4/8/16/32 (position cursors, packed
  length bounds, L1 bounds, ratio bounds, impact envelopes, group envelopes).
  The BM25 impact envelope is implemented (`posting/impacts.rs`), opt-in, and
  not a default.
- Query reads trust writer-produced directory and decoded-document invariants.
  Explicit deserialization and merge admission retain structural checks.
- In-block seeks: current/next-document probe, then a bounded binary search.
  Deferred term-frequency and position-prefix accounting on document movement.
- Bounded decoded-block intersections for conjunctions and phrase candidates;
  ordinary sparse seeks retain their existing policy. Fully overwriting decoders
  reuse initialized buffers. See [posting block execution](search-block-execution.md).
- Opt-in `IndexConfig::compact_text`: separate fixed-width posting descriptors,
  four-byte cursors where possible, and POS6 position directories. Opt-in
  `quantized_norms` applies byte4 norms to new ordinary text columns. These
  formats require metadata version 9; previous encodings remain readable.
  See [compact text storage](compact-text-format.md) for the experiment and limits.

Rejected; do not re-add:

- **Tiled in-block seek** (16-value tile maxima before a SIMD scan) and the
  earlier **SIMD linear scan** over the decoded block: correct, but their
  timings did not support selection over the probe + binary search
- **Exact-width Simd4x tails** for postings and positions (`simd4x-v1`):
  regressed on the merged ARM fixture; tails are written `Rounded` (codec 0,
  position tag 0). The reader still accepts the old exact tails.
- **Unbounded unaligned readers** (`read_unaligned::<u64>` past the slice end);
  every bit-packed array decodes through `horizontal_bp128::unpack_block_n`.
- **Elias-Fano, partitioned Elias-Fano, Roaring, vertical BP128** as index
  codecs.
- Silent decode fallbacks (unknown codec decoded as `Rounded`, zeroed TFs on a
  bad exception table). Post-admission decode failures are bugs and panic with
  a message naming the invariant.

## Container

```text
[stream][L0][optional descriptors][L1 docs][L1 bounds][cursors][ratios L0+L1][impact dir+records][footer]
```

| Section              | Size                                      | Present when                                                          |
| -------------------- | ----------------------------------------- | --------------------------------------------------------------------- |
| stream               | `stream_len`                              | always                                                                |
| L0                   | `l0_count × 16`                           | always                                                                |
| L1 docs              | `l1_count × 4` (`last_doc` per 8 blocks)  | always                                                                |
| L1 bounds            | `l1_count × 4` (packed `max_tf, min_len`) | flag 4                                                                |
| cursors              | `l0_count × 8` (`u64` positions before)   | flag 1                                                                |
| ratios               | `(l0_count + l1_count) × 4` (`f32`)       | flag 8                                                                |
| impact dir + records | `(records + 1) × 4` offsets, then records | flag 16 (`records = l0_count`), flag 32 adds `l1_count` group records |
| footer               | 44                                        | always                                                                |

L0 entry: `first_doc u32, last_doc u32, offset u32, bounds u32`. Flag 2 is
required: the bounds word packs `max_tf` (low 16 bits, saturating; readers
fall back to the list `max_tf` at 65,535) and `min_len` (high 16 bits). Block byte lengths are derived from neighbouring L0
offsets, never from the block header, so payloads may carry variable-length
exception tables.

### Footer

Legacy (24 bytes): `stream_len u64, l0_count u32, l1_count u32, doc_count u32,
max_tf u32`.

Extended (44 bytes): the legacy 24 bytes followed by `total_positions u64,
flags u32, min_len u32, magic u32` with magic `"BPL2"` = `0x324C_5042`
little-endian.

Detection: a list is extended iff it is at least 44 bytes long and its last
four bytes are the magic; otherwise it is legacy. The builder's `u16` term
frequencies keep a legacy `max_tf` far below the magic. A legacy list whose
`max_tf` equals the magic is ambiguous and is rejected by section-offset
validation rather than misread (pinned by
`legacy_footer_whose_max_tf_equals_the_magic_is_rejected_not_misread`).

| Flag | Meaning                                                                    |
| ---- | -------------------------------------------------------------------------- |
| 1    | position cursors: `u64` per L0 block                                       |
| 2    | packed `(max_tf, min_len)` L0 bounds; `min_len` in footer                  |
| 4    | L1 group bounds after L1 docs                                              |
| 8    | ratio bounds: `f32` minimum `length / tf` per L0 block and L1 group        |
| 16   | impact envelopes: offset directory + records, one per L0 block             |
| 32   | group envelopes appended to the impact table; requires 16 and 4            |
| 64   | four-byte block descriptors after L0; stream contains only packed arrays   |
| 128  | four-byte position cursors; requires flag 1 and total positions ≤ u32::MAX |

Unknown flags are rejected. Flag 16 requires flags 2 and 8.

With flag 64, descriptors store `count u16, doc_bits u8, tf_bits u8`; the first
document comes from L0. Admission checks fixed-width payload extents from this
metadata without reading payload pages. Pfor retains the legacy layout because
its exception framing is embedded in the payload. Decoded document content is
still checked against L0 before it is returned. Compatible compact copy merges
retain compact headers; mixed layouts may rebuild headers while copying arrays.

## Block header and codecs

Each block holds up to 128 postings: delta-coded doc ids then term
frequencies, each array packed by one codec. The 8-byte header is

```text
[count: u16][first_doc: u32][doc_bits: u8][tf_bits: u8]
```

with the codec id in the top two bits of `doc_bits` (low six bits = width,
values ≤ 32).

| codec     | id  | payload                                                                                                                                                            |
| --------- | --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Rounded` | 0   | `(count−1)` deltas at 0/8/16/32 bits, then `count` tfs at 0/8/16/32 bits (SIMD widening)                                                                           |
| `Packed`  | 1   | deltas bit-packed at the exact width, byte-padded; tfs likewise                                                                                                    |
| `Pfor`    | 2   | per array: `[n_exceptions: u8][packed low bits at width][exception (pos u8, high u32)…]`                                                                           |
| `Simd4x`  | 3   | full blocks: four-lane library packing of 128 gap-minus-one values (first gap zero) and 128 tfs; tails: horizontal exact packing of `count−1` gaps and `count` tfs |

`Pfor` uses the OptP4D width rule: minimise `n·b + exceptions·(8+32)` with at
most 10 % exceptions; exceptions store the high bits.

A **bitmap block** has `doc_bits = 0x3F` (codec bits `Rounded`, width 63, which
no delta codec emits) and stores `ceil((last_doc − first_doc + 1) / 64)`
little-endian `u64` words, bit `i` ↔ document `first_doc + i`, then
`Rounded` term frequencies. Its extent comes from the L0 range, so compact
descriptors stay metadata-only. `PostingCodec::RoundedBitmap` writes one
wherever it takes at most half the rounded delta bytes; headers never name
`RoundedBitmap`, and its other blocks are ordinary `Rounded` blocks.
Admission checks the first and last bits, the population and clear bits past
the range. Membership windows copy bitmap words, and membership probes and
ranked conjunctions test bits, without decoding IDs.

Merges copy blocks verbatim and patch only `first_doc` and the skip metadata,
so one list may mix codecs. `Simd4x` writers emit `Rounded` tails; readers
accept codec-3 tails from the first prototype (pinned by
`simd4x_exact_tail_blocks_decode_seek_and_copy_through_merge`).

**The codec id space is exhausted.** A fifth codec cannot be signalled in the
header's codec bits (the bitmap block form reuses an unused width instead). Adding one requires a new footer flag (rejected by current readers)
and an `INDEX_META_FORMAT_VERSION` bump so old binaries refuse the index
before touching a block.

Positions (`positions_v2.rs`) reuse the posting codec policy: header byte 3 is
a codec tag, 0 for rounded blocks and 1 for four-lane full blocks; unknown
tags are rejected at admission.

## Selection

| `-O` / `IndexOptimization` | posting codec   | term dictionary zstd |
| -------------------------- | --------------- | -------------------- |
| `adaptive` (default)       | `RoundedBitmap` | 9                    |
| `performance`              | `RoundedBitmap` | 1                    |
| `size`                     | `Pfor`          | 22                   |

### Simd4x

Opt-in (`--posting-codec simd4x`), using the `bitpacking` 0.9.3 four-lane
kernels. Measured on the full corpus with the same writer, document order and
gates as the rounded control
4,044,864,324 (about 20 % smaller); official TOP_10 geometric mean 803.338 →
824.067 µs (about 2.6 % slower). It is a space trade-off, not the default.

## Format gates

Metadata format **11** is required; indexes with any other stamp must be
rebuilt ([compatibility](compatibility.md)). See
[`INDEX_META_FORMAT_VERSION`](../summa-core/src/index/metadata.rs) and the
[SSTable format gates](../summa-core/src/structures/sstable.rs). The gate is
what protects older readers from the position codec tag; individual block
bytes are never converted.

## Query trust and explicit integrity checks

Normal segment queries trust Summa-produced postings and positions. The owning
`PostingListReader` parses the footer and constructs borrowed views without
scanning block headers, directory ordering, pruning metadata or position blocks.
Decoded document order and endpoints are not rechecked on this path. There is no
full-index audit at open and no validation cache, lock, budget or CLI option.

Explicit `BlockPostingList::deserialize` / `deserialize_zero_copy` still check
structure and decoded document order. `PositionStream::open` and merge admission
also retain their strict checks. Their malformed-input tests remain applicable to
those boundaries. Ordinary search is not an integrity audit of modified bytes.
I/O failures and unsupported envelopes still fail. Decoders establish slice
extents before unsafe kernels; detected posting decode errors retain the shared
constant-sized first-failure record so collectors do not hide a known failure.
Legacy document-indexed positions retain their existing materializing decoder.

<a id="bounded-reuse-of-posting-validation"></a>

### Selective remote conjunctions

Ranked, unpositioned conjunctions of ordinary same-field MUST terms on a lazy
posting file check the required terms in the dictionary before reading
postings. An absent term ends that segment. For a selective conjunction the
rarest term supplies the complete candidate set. The reader uses the BPL2
footer and L1 document ends to locate L0 groups, then coalesces nearby directory
and payload ranges. Selected blocks use the existing posting decoders. Ranking
uses the original document frequencies, query-order BM25 addition and the
standard score heap, including its tie rules.

The planner currently admits leads of at most 512 postings and looks for
another required term with at least 4,096 postings. For each interleaved
extent of at least 16 KiB, probing reads up to 16 coalesced ranges per directory
or payload batch. Footer, directory and payload bytes together are capped at
one quarter of the extent and 512 KiB. Compact descriptors, smaller extents
and probes that exceed the budget use the full reader. Complete membership
and position-aware requests keep their existing plans. Failures reading
selected ranges propagate to the caller.

### Remote MaxScore, phrase positions and read costs

For exact, plain single-field OR ranking with one long term and up to 512
postings in the remaining short terms, a private MaxScore pass establishes
a lower bound on the final kth score. It cannot publish a shared threshold.
The long term uses its original IDF. Every block overlapping a short-list
candidate is probed. Elsewhere, L1 and L0 maximum frequencies and minimum
lengths bound the score of a document that matches only the long term. A
strict comparison with the usual rounding margin retains ties. Competitive
blocks contribute all their documents. Original term order and the normal
MaxScore executor determine the final scores. Missing bounds, too few initial
hits, deletions, eligibility filters, proximity, chunking, and approximate
ranking keep the ordinary exhaustive I/O path.

For a lazy plain phrase of up to 16 terms with at most 256 lead documents,
intersect document lists before loading positions. Original posting cursors
select POS5 or POS6 payload blocks through the value directory, including
short blocks from merges. The position directory is capped at 32 MiB and
selected payloads use the standard range batch limits. No on-disk format
or publication change is required.

A lazy file shares timing estimates with its slices. Successful small reads
estimate latency and large reads estimate throughput. Completions below
0.5 ms are ignored to reduce cache bias. The planner charges each extra
serial round or concurrent wave one bandwidth-delay product (8 KiB cold,
clamped to 4 KiB through 1 MiB). A plan that costs at least one sequential
read falls back. Timing never changes eligibility or scores.

### Footer flags describe stored layout

The unknown-bit mask is the compile-time constant `0xff`, one test per footer.
The flags are format descriptors, not eight independent query-time decisions:

| Flags                                | Why readers retain them                                                                                         |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| Position cursors / short cursors     | Positions can be absent; four-byte cursors are valid only when totals fit u32.                                  |
| Length / L1 bounds                   | Existing lists encode bounds differently or omit group bounds.                                                  |
| Ratio / impact / group impact bounds | Optional pruning sections trade extra metadata and build cost for tighter bounds; short lists may omit impacts. |
| Compact headers                      | Compact streams relocate headers; Pfor currently retains inline exception framing.                              |

New writers already choose short cursors when eligible under compact encoding.
A default change cannot substitute for reading the flags of existing immutable
segments. Forcing every section present would add bytes and break compatibility.
No flag or writer default is changed by trusted query reads.

## Bounds metadata

<a id="experimental-ratio-bounds-2026-09-13-follow-up"></a>

### Length and ratio bounds (flags 2, 4, 8)

Per-block `(max_tf, min_len)` and per-group maxima/minima drive MaxScore
block skipping. Ratio bounds (`IndexConfig.posting_ratio_bounds`) add one
downward-rounded `f32` minimum `length / tf` per block and group (zero means
unknown), 4.5 bytes per full block. For `tf ≤ T` and `length / tf ≥ r`, BM25 is
bounded by `idf·(k1+1) / (1 + k1·((1−b)/T + b·r/avg))`; the query owner
evaluates it in f64 with the canonical scorer's rounding inflation. Lengths are
capped at `MAX_CHUNK_LENGTH` inside the constructor
(`from_posting_list_with_ratio_bounds`, `from_posting_list_with_impact_bounds`)
because persisted scoring lengths saturate there; callers cannot produce an

<a id="proposed-bm25-impact-envelope-research-not-implemented"></a>
<a id="whole-vocabulary-storage-audit-and-narrower-first-experiment"></a>

### BM25 impact envelopes (flags 16, 32)

Implemented, opt-in (`IndexConfig.posting_impact_bounds`,
`--posting-impact-bounds`); implies flags 2 and 8. For positive tf the BM25
factor depends on the minimum nonnegative linear combination of
`(1/tf, length/tf)`, so each block stores the lower convex hull of its
`(tf, effective_length)` pairs: sorted by descending tf then ascending length,
dominated points removed, orientation computed with exact `i128` products.
Records are `count u8 (1–8)` followed by that many unsigned-vint pairs (at most
81 bytes); an empty record means unknown (also used when the hull exceeds eight
points, never a truncated hull). Flag 32 appends one record per L1 group, the
complete minimum over its blocks; any unknown constituent makes the group
unknown. Copying merges keep L0 records byte-for-byte and copy aligned group
records; regrouped groups are recomputed from at most 64 stored points. The
query owner converts the weighted reciprocal minimum to a conservative bound
with the canonical scorer's guards; unsupported parameters or absent records
fall back to the extrema/ratio bound. Evidence:
The L0-only build was flat on the 100k ARM workload; group envelopes are an
opt-in experiment, not a default.

<a id="proposed-traversal-and-position-accounting-separation"></a>

## Cursor behaviour

- Opening a posting list borrows its L1 document ends and packed bounds from
  the validated `OwnedBytes` range. Four-byte little-endian views support
  unaligned files without allocating or copying two group arrays per query.
  Writers still construct owned bytes; the serialized representation is unchanged.
- `seek` compares with the current posting and the decoded block's last id
  first; leaving the block gallops over L1 group ends before a bounded L0
  search; inside a block it probes the next document, gallops to bound the
  remaining distance, then binary-searches that interval.
- The shared sorted-ID helper used by ranked term cursors scans eight IDs on
  AVX2-capable x86 CPUs with an unsigned comparison and packed match mask.
  SSE2 handles short tails and older x86 CPUs; ARM NEON and the portable
  fallback retain their existing kernels. Loads stay inside the supplied slice.
- Two-term ranked conjunctions intersect decoded blocks with local row offsets;
  cursor seek/decode still owns block transitions and validation. Compact
  128-document count/score batches use the same posting iterator kernels for
  copying IDs and retaining sorted candidates. Scoring opts into frequency
  decoding and the canonical batch formula; count-only batches do not.
- Document movement never decodes term frequencies. `term_freq`,
  `position_cursor` and window/run visitors initialise the block's frequencies
  on first use (inline `OnceLock` scratch, no per-cursor heap allocation
  beyond the 128-id buffer).
- Position cursors (flag 1) give the stream offset of a block; the per-posting
  offset is the block cursor plus the tf prefix, committed at most once per
  block by phrase consumers.

## Validation

- `posting::tests`: round trip, seek/advance equality and byte-identical
  `Rounded` output for every codec; mixed-codec concatenation; rejection of
  footers without the magic or length bounds; cursor, window and run
  accounting; content-corruption regressions; codec-3 tail fixture;
  mixed-cursor rejection.
- `posting::validation::tests`, `posting/merge_admission_tests.rs`: malformed
  headers, directories, exception tables and trailers rejected before output.
- `horizontal_bp128::tests`: every width and tail against a bit oracle, with
  the input placed before a protected page to catch over-reads.
- `bitpacking4x::tests`: canonical four-lane bytes for every width and tail.
- Integration: `tests/corrupt_posting_content.rs`, `tests/corrupt_text_postings.rs`,
  `tests/corrupt_text_positions.rs`, `tests/posting_reader_resources.rs`,
  `tests/simd_posting_format.rs`, `tests/impact_ranked_collection.rs`,
  `tests/ratio_chunked_collection.rs`.
  sequential decode and skip-seek on the production container.

### Unique-position certificate for exact phrase bounds

A term stream whose positions are strictly increasing within every document
allows exact phrase frequency to be bounded by any phrase term's frequency,
provided the **original first term** has this property. Distinct first starts
map injectively to the required position in every other term. Sloppy phrases
and streams containing duplicate first positions retain the original-first TF
bound. This changes pruning only, never occurrence counting or BM25 scores.

Current position streams use footer magic `POS5` (interleaved blocks) or `POS6`
(compact directory). The high bit of the footer's block count is the unique
positions certificate; the remaining 31 bits are the block count. Both layouts
support duplicate positions with the bit clear. There are no extra bytes.
Earlier position formats are rejected; existing indexes must be rebuilt. There
is no legacy decoder or migration path in query, merge, compaction, or reorder.

The canonical writer observes equality while sorting/delta-encoding each
document. Raw delta appends cannot certify document boundaries and clear the
property. Encoded concatenation combines certificates with logical AND;
doc-aligned compaction/reordering preserves the source certificate while copying
payloads. No query-time scan or schema/tokenizer inference establishes it.

For certified exact phrases the scorer chooses the rarest term for score
admission, uses that term's existing block metadata and TF/length bounds, and
only aligns other terms for competitive candidates. Scratch stays bounded as in
first-term admission. Writer, copied merge, deletion compaction, reorder,
duplicate-position, and sloppy-phrase cases are covered by regression tests.
measures the retained optimization; impact metadata remains opt-in.

### Optional remote accelerators (2.2.10)

For immutable, range-served snapshots, the asynchronous reader can use a
compact stored-document directory alongside the original v3 store. Enable
it explicitly before opening. An absent file falls back to v3. A malformed
file fails the open. The little-endian SD01 layout is magic, segment ID
(u128), block count (u32), then unsigned varints for each compressed length
and document count. Publish it with the same integrity guarantees as the
store. The reader validates contiguous coverage and keeps only exclusive
document and byte ends. For remote term dictionaries, a large optional
Bloom filter can be skipped after validating its header. Exact dictionary
lookup remains authoritative.

The native-remote feature extends the browser's paged length reader to
async-only clients using SliceCachingDirectory::with_range_reads. Run
queries through Searcher so a missing page triggers a replay. Idle length
pages have a configurable budget of 0 to 32 MiB per searcher. Errors and
cancellation release pending misses before the next query.

Frequent single-term queries may opt into a precomputed top 20. Select at
most 128 normalized terms by document frequency across at most 64 segments,
without dropping any postings. Publish one 233-byte row per term. A row
binds its payload to the caller's immutable generation identifier (which
must cover the index parts and scorer), normalized query and segment map.
The payload stores a count and 20 zero-padded little-endian triples of
segment slot (u16), local document (u32), and exact f32 score bits.
Authenticate the file independently. Regenerate it after any update,
including appends and scorer changes. Use the ordinary search path when
there is no row, the query is compound or structured, the offset is
nonzero, or the requested limit exceeds 20. Never substitute an empty
result for a failed range read or invalid row.

### Optional sealed scoring tail

External TermInfo tags 2 and 3 carry the same fields as tags 0 and 1
plus a nonzero unsigned varint scoring length. This many bytes follow
the ordinary posting extent in the same file, outside the block footer.
Older readers reject the new tags. Inline entries are unchanged.

In order, the tail contains the following sections determined by DF.

- DF ≥ 512. A 16-byte truncated SHA-256 checksum over the scoring
  context and payload, followed by 20 little-endian (u32 document,
  f32 score) pairs in rank order.
- 32 ≤ DF ≤ 2²³. A codec byte (0 raw, 1 Zstandard) followed by DF
  exact lengths in posting order. Values below 255 occupy one byte.
  Larger values use 255 followed by a little-endian u16. The decoder
  limits decompression to three bytes per document and requires complete
  consumption and strictly increasing, in-range posting IDs.

Serve all files from the same authenticated immutable generation.
See [the remote reader guide](paged-text-wasm.md#sealed-posting-lists).

### Opt-in impact postings

External tags 6 and 7 use the same dictionary fields as tags 2 and 3.
For 32,768 through 134,217,728 postings, the posting extent contains one
copy of each match. Its only scoring tail is the 176-byte rank section.
Exact lengths live in the pages. The position file retains document order.

All fixed-width integers are little-endian. The 24-byte header contains
`IMP1` or `IMP2`, u32 DF, u32 document count, u32 prefix capacity (2²¹) and the
first eight bytes of SHA-256 of the directory. Each 24-byte directory
entry covers 4,096 rows except the last, which may be short. It gives
four u32 values (exclusive end relative to the extent, largest document
ID, first TF and first length), then eight bytes of SHA-256 of the
encoded page. A length must fit a u16. The directory immediately follows
the header.

In IMP1 the payload starts directly after the entries. In IMP2 the
directory ends with one u64 length mask per ranked page in page order.
The first payload follows the masks. The directory checksum includes
all masks. Bit `min(length, 63)` is set for every length in that page.
The shared high bit only indicates possible membership. The writer
uses the same saturated u16 values as the encoded runs. Readers check
each first length on open and recompute the mask for every decoded
ranked page. This adds eight bytes per ranked page, at most 4 KiB
per list. Residual pages have no masks.

The opt-in writer emits IMP2. Existing IMP1 lists remain readable.
Both versions use the same term tags, scoring tail and page payload
encoding. A range reader fetches the IMP2 directory size capped at
the posting extent, which may include up to 4 KiB of IMP1 payload.
Older readers reject IMP2 when opening its posting directory. The
single-term rank shortcut can read the unchanged tail without opening
the directory. Upgrade readers before publishing a new generation.

The first 512 pages, or the whole list if shorter, are ordered by descending
unit-IDF BM25 with ties broken by ascending TF, length and document ID.
Remaining pages each cover a disjoint interval of the remaining IDs, in
ascending interval order. Within each page the same score ordering applies.
Each payload starts with 0 for raw or 1 for Zstandard and expands to at
most 64 KiB. Runs use unsigned varints for TF, length, count and increasing
document ID gaps, resetting the previous ID to zero at each run.

Read from an authenticated immutable snapshot. Checksums detect accidental
damage to fetched bytes. They cannot establish the correctness of bounds
in untrusted publisher output. Sealing is an explicit native operation.
During scans and merges the decoder sorts the prefix by document ID and
merges it with one restored residual page at a time. Original position
cursors follow from cumulative TF. Ordinary source blocks still use their
existing copy path.
