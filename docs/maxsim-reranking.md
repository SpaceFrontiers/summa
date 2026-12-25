# MaxSim (late interaction)

Status: opt-in. Reranker since 2.2.16, L1 branch since 2.2.17. No format change;
existing indexes and requests are unaffected.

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

## Which form to use

| Wanted | Request |
| --- | --- |
| Late score mixed with other scores | `MaxSimQuery` branch, `L1Ranking.formula` over its name |
| Late score of every candidate | the branch with `score_depth` 0 |
| Late score of the best of each sub-search only | the branch with `score_depth` N |
| Late score alone orders the page | `Reranker.maxsim_vectors` |

All forms share one scorer, so a document's score is the same in each.

## L1 branch

`MaxSimQuery {field, vectors}` is a [fusion branch](candidate-rescoring.md) with
`score_only` and `SCORE_SCOPE_DOCUMENT`. It cannot nominate, be a passage score
or share a branch with another query; each is an error. Its score is the plain
sum. Wrap it in `BoostQuery` with `1 / query vectors` for the mean, so that one
formula serves queries of any length:

```
late (score_only, score_depth: 100): boost(1/14, max_sim(late, vectors))
formula: "late + 0.5 * dense"    missing_values: {late: 0}
```

`score_depth` works on any `score_only` branch. The branch is then computed only
for documents among the first N of at least one nominating branch, each in its
own order. The others, like documents without stored vectors, miss the feature
and take `missing_values` (zero unless set). Choose that value below real
scores if unscored documents must not pass scored ones. Raw exports omit it.

A document's score depends on nothing but the query and its own vectors, so
shards compute it, apply the formula and return the best `offset + limit`
documents with their scores. The broker repeats the formula and merges. Stored
vectors never leave the shard: sending them would move about 4 KB a document at
32 vectors to compute the same number later. `score_depth` applies on each
shard, so more than N per branch may be scored in all, and the N best of the
whole index always are.

A server before 2.2.17 rejects `max_sim` but ignores `score_depth`, which then
scores every candidate. Update shards before relying on it.

## Reranker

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
request, all branches together; two million stored vectors and 1 GiB, as for the
other rerankers. Over a limit the request fails; nothing is cut silently.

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
