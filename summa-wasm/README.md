# summa-wasm

Browser search and indexing through the shared Rust engine. `LocalIndex` is
writable; `RemoteIndex` (HTTP) and `IpfsIndex` (fetch callbacks) are read-only.
Remote readers cache slices in memory and optionally IndexedDB.

## Quick start

```bash
npm install summa-wasm
```

```js
import init, { LocalIndex } from "summa-wasm";

await init();
const index = await LocalIndex.create(`index articles {
  field id: text<raw> [primary, stored]
  field title: text<en_stem> [indexed, stored]
}`);
await index.addDocument({ id: "1", title: "Search with Rust" });
await index.commit();
const results = await index.search("rust", 10);
const { segment_id, doc_id } = results.hits[0].address;
const doc = await index.getDocument(segment_id, doc_id);
```

See [SDL](../docs/schema.md) and [query syntax](../docs/query-language.md).

## Persistent local indexes

`LocalIndex.withStorage(storage, sdl)` creates or reopens an index and saves
changed files on commit. Supply this interface:

```ts
interface IFilesStorage {
  write(name: string, buffer: ArrayBuffer): Promise<void>;
  get(name: string): Promise<ArrayBuffer | null>;
  delete(names: string[]): Promise<void>;
  list(): Promise<string[]>;
}
```

Use one writable index per storage namespace and atomic per-file replacement.
IndexedDB, OPFS, and encryption are storage-adapter choices.

## Remote indexes

Both `load()` and the fallback in `load_with_idb_cache()` request
`index.slicecache` through the current global object's Fetch API, including
inside a dedicated worker. Publish the bytes from `export_cache()` alongside
the same immutable index. Use `RemoteIndex.with_cache_size(url, bytes)` to
fit the exported slices when they exceed the 10 MiB default. A missing
cache falls back to ordinary index reads.

```js
import init, { RemoteIndex, IpfsIndex } from "summa-wasm";

await init();
const index = new RemoteIndex("https://example.com/my-index/");
await index.load_with_idb_cache(); // Use load() to skip persistent cache restore.
const results = await index.search("rust", 10);
await index.save_cache_to_idb();

const ipfs = new IpfsIndex("/ipfs/YOUR_CID");
await ipfs.load(fetchFn, sizeFn);
```

HTTP hosting must support range requests and cross-origin access when needed.
IPFS callbacks:

```ts
type FetchFn = (
  path: string,
  start?: number,
  end?: number,
) => Promise<Uint8Array>;
type SizeFn = (path: string) => Promise<number>;
```

## API reference

All three indexes support `search(query, limit)` and `searchStructured(request)`.
Other method names differ:

| Operation                      | LocalIndex                                        | RemoteIndex / IpfsIndex                                             |
| ------------------------------ | ------------------------------------------------- | ------------------------------------------------------------------- |
| Paginated search               | `searchOffset(query, limit, offset)`              | `search_offset(query, limit, offset)`                               |
| Stored document                | `getDocument(segmentId, docId)`                   | `get_document(segmentId, docId)`                                    |
| Selected fields                | `getDocumentWithFields(segmentId, docId, fields)` | `getDocumentWithFields(segmentId, docId, fields)`                   |
| Counts / fields                | `numDocs()`, `pendingDocs()`, `fieldNames()`      | `num_docs()`, `num_segments()`, `field_names()`, `default_fields()` |
| Ingest                         | `addDocument(doc)`, `addDocuments(docs)`          | —                                                                   |
| Publish / discard pending work | `commit()`, `abort()`                             | —                                                                   |

Remote indexes also expose `with_cache_size`, `cache_stats`, `network_stats`,
`reset_network_stats`, `export_cache`, `import_cache`, `save_cache_to_idb`,
`load_cache_from_idb`, and `clear_idb_cache`. `IndexRegistry` manages named HTTP
indexes with `add_remote`, `remove`, `list`, and `search`.

For exact signatures, use the generated `pkg/summa_wasm.d.ts` after building.
Set diagnostics with `set_log_level("debug")`; the default is `warn`.

## Structured query API

```js
const results = await index.searchStructured({
  query: { match: { field: "title", text: "rust search" } },
  limit: 10,
  fieldsToLoad: ["title"],
});
// { hits: [{ address, score, doc: { title: "..." } }], total_hits }
```

Requests use camelCase; responses use snake_case. Supported variants are
`term`, `match`, `phrase`, `boolean`, `prefix`, `sparseVector`, `denseVector`,
and top-level `fusion`. Term/prefix payloads use `value`, while match/phrase
use `text`. Fusion supports `rrf` and `normalizedWeightedSum`.
See the [request definitions](src/query.rs); server L1 and reranker options
are not exposed by this adapter.

## Structured search diagnostics

`includeRrfScores: true` adds fusion attribution; `tracing: true` captures bounded
branch nominations and selected addresses without changing retrieval depth or
ranking. Discarded candidates have no stored fields. Traces contain one local
shard. The diagnostic window is capped at 10,000 and JSON responses at 64 MiB;
oversized exports fail. See [candidate diagnostics](../docs/candidate-rescoring.md).

## Delete and upsert local documents

A text primary key enables whole-document deletion and full replacement,
including all chunks and indexed-only values:

```js
await index.upsertDocument({ id: "1", title: "Updated title" });
await index.upsertDocument({ id: "1", title: "Latest title" });
await index.commit();
index.deleteDocument("1");
await index.commit();
```

Staged rows may be replaced/deleted before commit; the latest accepted version
wins. Optional [content hashes](../docs/content-deduplication.md) skip unchanged
upserts. `deleteDocuments(keys)` and `await upsertDocuments(docs)` return
`{ acceptedCount, errors: [{ index, error }] }`; inspect errors and commit accepted
work. `abort()` discards the entire pending transaction.

A failed builder requires abort. A failed storage commit can be retried without
replaying mutations. Batches allow 100,000 deletion keys / 8 MiB key bytes or
1,000 replacements / 32 MiB JSON. Physical compaction uses native core, CLI, or
the server. See [row deletion](../docs/row-deletion.md).

## Building

From the repository root, with `wasm-pack`, LLVM, and Node.js 22.12+:

```bash
cd summa-wasm
bash build.sh
npm ci
npm test -- --run
```

`build.sh` selects available LLVM tools for zstd cross-compilation and generates
`pkg/`. The root `package.json` is the private test harness; `pkg/` is the
publishable package. For a browser UI, see [summa-web](../summa-web/README.md).

## Paged HTTP text search

`RemoteIndex` automatically fetches plain U16 text lengths on demand for both `load()` and `load_with_idb_cache()`. Use an immutable base URL with HEAD and byte-range support. Text, offset and structured queries use the same scoring path. Chunked fields, byte norms and reordered maps keep their complete map reader. See the [paging design](../docs/paged-text-wasm.md) for request sizes, retries and memory limits.

## Optional remote accelerators

Call `index.set_compact_metadata(true)` before loading an immutable index
to probe for compact stored-document directories and skip large Bloom
payloads. After loading, `index.set_norm_retention(bytes)` caps idle scoring
pages. Inspect `index.cache_stats().norm_bytes` separately from slice bytes.

For a small set of common words, a publisher can rank the first 20 hits
once using the exact browser build. Supply a Uint8Array of 32 bytes that
identifies the immutable index and scorer. Publish the rows and lookup
keys together with that generation. The core method
`Searcher::first_page_terms` selects keys by document frequency.

```js
// At publication, for a term that normalizes to itself
const row = await index.precompute_first_page("common", generation);

// In the reader, load one authenticated row for an eligible query
async function search(query, limit, offset) {
  const key = index.first_page_term(query);
  if (offset === 0 && limit >= 1 && limit <= 20 && key && keys.has(key)) {
    const bytes = await fetchVerifiedRow(key);
    return index.read_first_page(query, limit, generation, bytes);
  }
  return index.search_offset(query, limit, offset);
}
```

A mismatched term, generation, segment map or damaged row throws. The
[format contract](../docs/posting-codecs.md) describes limits and fallback.

For plain terms whose scattered matches would read many pages, a publisher
can generate [exact posting lengths](../docs/paged-text-wasm.md#opt-in-exact-lengths-in-posting-order).
Use local files for generation because this needs all matching document
lengths. The consumer uses the usual scorer with the supplied lengths.
Serialize calls on this index while the exclusive search is running.

```js
const row = await publisher.precompute_posting_lengths("biology");
// Publish under publisher.first_page_term("biology") for this snapshot.
const hits = await index.search_with_posting_lengths("biology", 20, 40, row);
```

For cold opens, export the slices immediately after loading the immutable
snapshot with `index.export_cache()`. Publish them as `index.slicecache`.
Both workers and windows use the current global fetch function. Size the
cache with `RemoteIndex.with_cache_size(url, bytes)` before calling load.
