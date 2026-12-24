# MaxSim reranking (late interaction)

Status: opt-in, 2.2.16. No format change; existing indexes and requests are
unaffected.

A late-interaction encoder (ColBERT and its successors) gives a text or picture
one small vector per token instead of one large vector. A query scores a
document by MaxSim: for each query vector its best dot product among the
document's vectors, summed. Summa applies it to candidates another query found.
It does not nominate by it.

## Storage

The document's vectors are repeated values of an ordinary dense field:

```
field late: dense_vector<128, uint8> [indexed<flat>]
```

Leave out `stored`: it would keep a second, larger copy in the document store.
`flat` stores them once, in document order, with a 6-byte document and ordinal
entry each. They are read only for candidates and stay evictable. `uint8` maps
`[-1, 1]` to 256 steps shared by all vectors: 134 bytes a vector at 128
dimensions. Merges copy the values as for any flat field. Limiting how many
vectors a document has is the writer's choice; grouping similar token vectors
and storing the group means keeps most of the quality.

Binary fields are not supported: a request for one is an error.

## Request

`Reranker.maxsim_vectors` holds the query vectors one after another, each of
the field's dimension. It excludes `vector`, `binary_vector`,
`matryoshka_dims` and the combiner; setting any of them is an error. `rrf_k`
works as for the other rerankers. The score is the plain sum, so its scale
grows with the number of query vectors: divide by it to compare queries or to
add a first-stage cosine.

- Candidates without a stored vector are dropped, logged and counted in
  `summa_rerank_candidates_skipped_total{kind="maxsim"}`.
- Hits carry no ordinal scores: a match is spread over the vectors.
- A server before 2.2.16 does not know the field and rejects the request for
  its missing `vector`.

## Limits

At most 256 query vectors; 16 million pairs of a query and a stored vector per
request; the two million stored vectors and 1 GiB shared with the other
rerankers. Over a limit the request fails; nothing is cut silently.

## Execution

Candidates are grouped by segment (eight at once) and read in stored order in
batches of at most 4,096 vectors and 8 MiB. Scoring runs on the search pool
document by document, so one document's vectors stay in the processor's cache
while every query vector passes over them.

For `uint8` fields the query vectors are cut to signed bytes as well, and
whole-number dot products find each one's best stored vector: 32 values per
instruction with AVX-VNNI or AVX-512 VNNI, 16 with AVX2, eight stored vectors
side by side. Only the best one is then scored exactly, so scores are those of
the dense reranker. A near tie may go to the runner-up, within the rounding of
the query. Other element types use the kernels of the dense reranker. Native and async directories take the same path.
