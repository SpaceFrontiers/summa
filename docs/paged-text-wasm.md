# Paged document lengths in browser search

A read-only client with one indexed plain text field can open each segment using the 40-byte header of its existing U16 document-length column. The reader checks the field, version, count and byte extent. A different encoding or a chunked field requires the ordinary reader. The writer still stores exact row statistics for maintenance. The read-only path never uses those columns.

The paged reader owns its searcher privately. Only a query pass that reads every required scoring length can return results. A miss records the page and uses the maximum U16 length during that discarded pass to avoid raising the competitive threshold too early. Summa batches reads across segments, then repeats the same query with exact lengths. After repeated misses it prefetches remaining pages in the affected segment. Reads, retries and resident memory are bounded. A failed request or exhausted budget fails the query. There is no segment selection and no change to index bytes.

The index must be immutable for the lifetime of the reader. Compare result addresses, scores and stored documents with the ordinary reader. Measure open and query bytes separately. Common terms can touch every page and may cost more CPU than using the eager reader.

The reader batches consecutive 16 KiB pages into requests of at most 256 KiB and uses the shared eight-read scheduler. Each query admits up to eight scoring passes and 512 MiB of norm pages. Between queries it keeps at most 32 MiB of those pages when starting the next search. The HTTP slice cache and document store are separate. Failed reads leave completed pages reusable. A new query clears outstanding requests.
