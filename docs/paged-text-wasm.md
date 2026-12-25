# Paged document lengths in browser search

`RemoteIndex.load()` and `load_with_idb_cache()` automatically use byte ranges for BM25 document lengths on an immutable HTTP index. A plain text field with U16 lengths needs a 40-byte prefix at open. For multiple indexed text fields the upper bound is 12 bytes plus 28 bytes per field. The existing file parser checks the version, section kinds, offsets, uniqueness and file extent. Each paged column must match its schema field and segment document count.

The browser still reads the complete map for chunked fields, reordered document maps and byte norms. These layouts need additional validation. The HTTP searcher skips the writer's row statistics. Native writers and readers keep their existing format and checks. Local and whole-file callback directories keep their existing loading behavior.

## Exact scoring

A synchronous scorer can encounter a document length that has yet to arrive. It marks the page missing and uses the maximum U16 length for that pass. The searcher discards the entire pass, fetches the missing ranges, then repeats scoring across all segments with fresh thresholds and heaps. A pass with no missing lengths can return results. Pagination, structured queries, and each fusion branch go through the same scoring boundary before any document hydration or fusion.

The searcher serializes scoring passes that share page state, including overlapping JavaScript calls. Independent segment reads within one pass can still overlap. Cancellation releases the lock and the next query clears outstanding misses. Rust WASM callers enabling `SliceCachingDirectory::with_range_reads` must use the async `Searcher` APIs. Synchronous traversal of a missing length outside the replay boundary is unsupported.

## Resource limits

The reader batches adjacent 16 KiB pages into requests of at most 256 KiB and uses the shared eight-read scheduler. After two retries it requests the remaining pages of any column still missing data. A branch gets at most eight scoring passes and 512 MiB of length pages. The next branch trims retained pages to 32 MiB before scoring. The HTTP slice cache and stored-document cache have separate budgets. Failed reads and exhausted budgets return errors.

Common terms can touch every page and add CPU work on replay. Measure both load and query traffic, including warm repeats. Keep the URL immutable for the lifetime of its cached entries. Publish a new URL when replacing a generation.

## Opt-in exact lengths in posting order

For a plain single-term query, widely scattered matches can touch almost the
entire column. A publisher can use `Searcher::precompute_posting_lengths`
on a local immutable snapshot. Serve one authenticated row per selected
normalized term. This is a derived file that can be rebuilt without writing
the posting lists. Choose terms from measured traffic and a byte budget.
For a top-20-only workload, a precomputed first page is usually smaller.
Length rows support other page sizes and offsets.

The v1 row starts with a 32-byte SHA-256 digest, then a codec byte (0 raw,
1 Zstandard level 1 when smaller), then the payload. The digest covers
`summa-posting-lengths-v1`, the little-endian u32 field number and normalized
UTF-8 byte length, the normalized bytes, the u8 segment count, each segment's
little-endian u128 ID and u32 document count in reader order, then the codec
and encoded payload. Immutable segment identities must never be reused.
Authenticate the snapshot and derived files together. This checksum only
detects accidental damage and mismatches.

In segment and posting order, each original U16 field length below 255
uses one byte. The rest use 255 followed by the exact little-endian U16.
The row omits document IDs, frequencies, positions, and scores. The reader
checks the digest, validates counts against the posting lists, and bounds
decoding to three bytes per posting. Up to 64 segments and 4,194,304
postings are supported, with up to 24 MiB of temporary ID and length arrays
plus encoded and decoded buffers. Reading IDs adds a posting traversal.
Size the slice cache to retain the postings for the ordinary scorer or they
can be fetched again.

`query_with_posting_lengths` requires exclusive use of a paged reader.
Its temporary lookup is released on return, error, or cancellation.
Uncovered documents keep the ordinary page path. Use ordinary search
when no row was published, for structured queries, mapped fields, or
other ineligible input. A supplied but invalid row returns an error.

## Paged store directories

To avoid loading every stored-document offset when a remote index opens,
export `segment.store().write_paged_directory(writer)` into the existing
`.sdir` part. Use a private staging path and publish it together with
the matching v3 store and regenerated startup cache. Enable
`set_compact_metadata(true)` before loading a remote index. The normal
v3 writer is unchanged. A missing part selects the native directory.
A present, malformed part fails the operation.

Up to 512 blocks the writer uses SD01. Larger exports use SD02. Old
readers reject SD02. Upgrade them first, or keep exporting SD01 with
`write_compact_directory`. A new reader can encounter either format.
Large legacy SD01 parts require an extra prefix probe without a warm
slice cache. This does not change the stored document or posting bytes.

All integers below are unsigned little-endian. Each digest is the first
16 bytes of SHA-256. Serve all parts from one authenticated immutable
snapshot. Digests only check consistency within that snapshot.

* The 40-byte header holds `SD02`, the u128 segment ID, u32 block count,
  and digest of the complete routing table. The count must match the
  v3 directory extent.
* Each 32-byte row covers 512 consecutive blocks except the last, which
  can be shorter. It records three exclusive ends (u32 document ID,
  u64 byte offset in the store, u32 byte offset relative to the leaf
  area) followed by the digest of that leaf. The first row starts at
  three implicit zeros. The leaf area follows the last row.
* Leaves store the same unsigned varint pairs as SD01, compressed
  block length followed by document count. A leaf is at most 5,120
  bytes. The reader checks its digest, consumes exactly the expected
  pairs, and verifies that both cumulative totals reach its row ends.

Open reads the routing table and header in one range, capped at 32 MiB.
A lookup reads a single leaf before requesting the document block.
The slice cache owns leaf reuse. Batch preparation reads each needed
leaf once per segment, under the existing 32-address limit. At most
160 KiB of directory reads precede the 8 MiB payload allowance. Resolved
block addresses stay in the batch. No per-segment decoded leaf cache
is allocated.

Whole-store maintenance requires the ordinary store index. Rust callers
of `AsyncStoreReader::raw_blocks` and `SegmentReader::store_raw_blocks`
must now handle an `io::Result`. They return `Unsupported` on a paged
directory. Reopen with compact metadata disabled before merging,
diagnosing or exporting that directory again.

## Sealed posting lists

For one immutable, deletion-free segment, call
`Searcher::write_paged_postings(field, terms, post)` on a native build
worker. The field must be single-valued plain text with exact lengths.
Pass new buffered writers in a private staging directory. Finish both,
assign a new segment ID, regenerate ID-bound store metadata and the
startup cache, then atomically publish the generation. The operation
streams the dictionary, copies the encoded blocks and keeps the original
position offsets and document IDs. It never reads stored documents.
The ordinary writer remains the default.

The remote reader automatically uses this layout through the normal
query API. Single-term windows within the first 20 hits can read 176
bytes after the block list for terms with at least 512 matches. The
native scorer computes those hits using the original term bytes. The
reader checks the field, term, BM25 settings, statistics, hit order and
checksum. Multi-segment and deletion views bypass these rankings. A merge
copies only the ordinary encoded blocks. Seal its output again to include
new rankings.

For 32 through 8,388,608 matches, the reader can also obtain the exact
length of each matching document in posting order. During one replayable
query, up to 8,388,608 pairs (48 MiB) across all fields and segments and
64 lists per column may be retained. Duplicates share a list. Completion,
failure and cancellation drop all of them. Uncovered IDs use the ordinary
paged column. This optimizes normalization for compounds and phrases,
without changing how they match or score. It does not bound the cost of
the actual posting lists, positions or document hydration. Apply request
and byte limits at the transport boundary.

### Progressive remote top-k

For large immutable plain-text indexes, `Searcher::write_impact_postings`
opts into [impact pages](posting-codecs.md#opt-in-impact-postings)
instead of the standard encoding for frequent terms. Follow the same
private build and atomic publication steps above. Seal the ordinary
source once. Upgrade all readers before switching generations. The
physical order and rank tail depend on the exact scoring parameters.

A lazy reader of one deletion-free segment uses these pages for windows
ending at hit 20 or earlier. For two to eight plain terms in a single
AND or OR, it reads high-scoring pages first. Only complete AND matches
set the threshold. Partial OR scores give lower bounds. A page can be
skipped when its maximum plus the other terms' maxima is strictly below
that threshold. Equality remains eligible so ties are deterministic.
Once one term supplies all possible winners, document intervals narrow
the remaining reads. Verification probes the most promising
intervals first and uses confirmed matches to tighten the threshold.
Subsequent reads combine nearby pages in document order, bridging at
most 12 KiB per gap. Only selected pages contribute scores.

An OR may mix impact terms with ordinary lists below 32,768 documents.
The reader scores each short list once, accounts for it in the same row
budget and includes its exact maximum in the pruning bound. Missing
optional terms contribute zero. Short lists use the same scoring tails
as the general reader, with exact length probes below 32 documents.
A query reduced to one term by stop-word filtering can use the stored
top 20 directly. Explicit requirements retain their query semantics.

For selective AND with at most 512 candidates from the rarest list,
a known document has the same length across all terms of that field.
IMP2 can skip ranked pages whose masks have no candidate length in
common. Use resident exact values from the lead posting or length
column. A single candidate can fetch its missing two bytes once and
reuse them for scoring. For multiple candidates a missing value disables
the mask. A provisional length from a pending page fault is never used
for page selection. In both formats, equal (TF, length) keys at adjacent
ranked page starts prove the earlier page is a single run with increasing
IDs. Its last ID can exclude candidates on either side of a run boundary.

The reader submits up to eight disjoint spans concurrently if they total
at most 512 KiB. For larger or more fragmented selections, it keeps
the largest gap unread and groups the other pages into at most two
spans. Each span splits at the usual 4 MiB read limit. Residual pages
route by document interval. A candidate already found among the
score-ordered pages needs none; adjacent pages the others need are read
as one range, up to eight ranges at once. Every candidate must match an actual
posting before it contributes to a result.

For eligible exact two-token phrases, the reader intersects document
IDs, recovers logical position cursors and checks positions in growing
batches (32, 96, then the rest) ordered by an upper bound on phrase
frequency. Candidates below the current last result are dropped before a
batch is read, and both terms are read side by side. That bound uses the first
term's frequency because repeated starts can share the same second
position. Unselective verification may need the full position stream.
Word-pair rewrites, slop, other query shapes and ordinary postings retain
their existing scorer.

The progressive Boolean reader budgets 12 × 2²⁰ decoded rows and limits
contiguous reads to 4 MiB. A selective residual join can request up to
384 ranges, each up to 512 KiB, in batches of at most eight.
Phrase selection requires the shorter list to have at
most 2²¹ rows and the other at most 10 × 2²⁰. Portable ordinary restoration
limits an individual impact list to 2²³ rows. Exceeding a working budget
returns a query error. These limits do not replace the transport's byte
and request limits. A caller that needs deeper pages or complete counts
should budget for a conventional scan.

## Paged term routing

`SSTableWriter::finish_paged` opts into STB6 above 128 blocks.
`Searcher::write_impact_postings` uses it for the sealed term table and
disables Bloom construction. The ordinary writer and
`write_paged_postings` keep STB5. Both formats open through the same reader
automatically. Upgrade readers before sealing a new immutable generation
and regenerate its startup cache. Older readers reject STB6. Never
substitute a new table under an existing cache or segment identity.

STB6 retains STB5's independently compressed data blocks, optional Zstd
dictionary and 37-byte little-endian footer. The magic is 0x53544236.
Offset 0 of the footer is the end of the data blocks. Offset 16 now
records the start of the root. The pages sit between those two offsets.
The root ends at the dictionary or the footer. No Bloom filter is stored.

* Each page uses the existing mmap block index encoding with 128 fences
  (possibly fewer on the last page). Block addresses are relative to the
  start of that group's data. Keys use prefix compression with restarts.
* The root begins with a u32 block count. Each group records the length
  of its first key (u32), that key, the first data offset (u64), the
  exclusive page end (u64), and a 16-byte digest of the page. Both
  offsets are absolute. The root ends with its own 16-byte digest.
  Digests are the first 16 bytes of SHA-256. The enclosing immutable
  snapshot still needs authentication.
* Open verifies the root and monotone fences. A page read checks its
  digest, block count, first key, next key boundary and exact coverage of
  the group's data extent before exposing a result. Errors propagate.
  Maximums are 16 MiB for a root, 64 KiB for an encoded page and for the
  sum of source key lengths in a group, and 4 KiB for a fence key.
  An oversized export fails. Discard the staged output and use STB5.
* Each table keeps one decoded page for scans. The slice cache can retain
  other page bytes within its existing budget. A cold point lookup adds
  one dependent range before the existing data block. Batched lookups
  order keys by page and restore input order. Whole-table leading
  prefetch skips STB6. Iteration and bounded prefix scans use demand reads.
  Synchronous queries require an inline file handle.

On STB6, eligible Boolean top-k queries, required terms, remote MaxScore
and phrases look up as many as eight terms concurrently. This lets a range transport combine same-file requests for
independent terms. Results are consumed in query order. The transport
controls deduplication and batching. Cached or out-of-phase reads can
change the number of requests. Flat tables retain sequential eligibility
checks. The posting, position and scoring budgets are unchanged.
