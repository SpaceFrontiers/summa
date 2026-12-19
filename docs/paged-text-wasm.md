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
