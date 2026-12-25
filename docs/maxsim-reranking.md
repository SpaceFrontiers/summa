# MaxSim (late interaction)

Status: opt-in. Reranker since 2.2.16, L1 branch since 2.2.17, `maxsim` index
since 2.2.20. Existing indexes and requests are unaffected.

A late-interaction encoder (ColBERT and its successors) gives a text or picture
one small vector per token instead of one large vector. A query scores a
document by MaxSim: for each query vector its best dot product among the
document's vectors, summed. Summa applies it to candidates another query found.
It does not nominate by it.

## Storage

The document's vectors are repeated values of a dense field, best with the index
made for them:

```
field late: dense_vector<128> [indexed<maxsim>]             # 2 bits a dimension
field late: dense_vector<128> [indexed<maxsim, bits: 4>]    # 1, 2 or 4
field late: dense_vector<128, uint8> [indexed<flat>]        # whole vectors
```

Leave out `stored`: it would keep a second, larger copy in the document store.
Vectors are read only for candidates and stay evictable. Merges copy them.

| Field of 128 dimensions | Bytes a vector | Bytes a document | 32 vectors |
| --- | ---: | ---: | ---: |
| `flat`, `uint8` | 134 | | 4,288 |
| `maxsim`, 4 bits | 68 | 136 | 2,312 |
| `maxsim`, 2 bits | 36 | 136 | 1,288 |
| `maxsim`, 1 bit | 20 | 136 | 776 |

`flat` holds a 6-byte document and ordinal entry a vector, `maxsim` an 8-byte
one a document. These tables are what stays in memory.

A `maxsim` field serves MaxSim alone. Searching it, scoring candidates by it as
a dense vector or reranking by one vector is an error, and so are options that
shape a search, such as `nprobe`. The type and its bits are fixed when the field
is created: to change them, index the documents again. Retrieved values are the
decoded vectors, at unit length. A server that does not know `maxsim` cannot
open the index.

### How `maxsim` stores vectors

The late vectors of one document point much the same way. What they share says
nothing about which document is better, yet takes most of the range of a plain
low-bit code. Each document therefore keeps the mean of its vectors once, a byte
a dimension, and each vector only its difference from that mean: a code of a few
bits a dimension and two 2-byte factors. One restores the difference's length,
the other makes the decoded vector a unit vector again. Nothing is trained, so
there is no codebook to build, version or share between segments.

### Choosing bits and vectors

15,967 figures of scientific papers with 63 judged questions, encoded by a 9B
late model; similar token vectors were grouped and the group means stored.
Agreement compares with MaxSim over all token vectors: the share of its first
ten found, and the rank correlation within the 100 best by a dense vector.

| Vectors, format | Bytes | Same first ten | Rank correlation | nDCG@5 with dense |
| --- | ---: | ---: | ---: | ---: |
| 32, `uint8` | 4,288 | 0.662 | 0.803 | 0.851 |
| 32, 4 bits | 2,312 | 0.675 | 0.814 | 0.856 |
| 32, 2 bits | 1,288 | 0.663 | 0.803 | 0.856 |
| 32, 1 bit | 776 | 0.608 | 0.751 | 0.841 |
| 64, `uint8` | 8,576 | 0.741 | 0.897 | |
| 64, 4 bits | 4,488 | 0.751 | 0.908 | 0.851 |
| 64, 2 bits | 2,440 | 0.735 | 0.886 | 0.848 |
| 64, 1 bit | 1,416 | 0.662 | 0.812 | 0.840 |

The rows of 32 come from an index, those of 64 from a model of the same
arithmetic. Differences of nDCG here are within the noise of 63 questions;
agreement is the finer guide.

- Two bits rank like `uint8` in under a third of the space.
- Room is better spent on vectors than on bits: 64 vectors of 2 bits agree more
  than 32 of any width. [Count Bytes, Not Vectors](https://arxiv.org/abs/2612.23342)
  finds the same for page pictures.
- One bit without the mean agreed far less in a separate run of 128 vectors
  (0.47 against 0.71).
- Product quantization needs trained codebooks for little or nothing. Along
  dimensions it reached 0.746 / 0.891 against 0.730 / 0.887 for scalar codes of
  equal size with 64 vectors, and less than them with 32;
  [across vectors](#product-quantization) it was no better.

### Product quantization

A codebook for each dimension and each group of vector positions codes the same
dimension of several vectors in one byte. It suits models that emit a fixed
number of vectors with a role each and are trained with the codebooks. Group
means have neither, and codebooks fitted on half of the figures gave, for 32
vectors:

| Bytes | Across vectors | One scalar code a value |
| ---: | ---: | ---: |
| 1,024 | 0.663 / 0.801 | 0.663 / 0.800 |
| 512 | 0.594 / 0.749 | 0.603 / 0.765 |

The scalar codes here subtract one mean of the whole corpus, which saves the
document's own. Summa keeps a mean per document because the corpus mean would
have to be trained and fixed before the first commit.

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

`maxsim` fields are read a document at a time, without a separate read for its
mean. Codes are spread to a byte each in windows of 16 KB and go through the
same whole-number kernels; each score adds the query's product with the mean.
Nothing is multiplied again: rounding the query to signed bytes moves a score far
less than the codes do.

`cargo run --release -p summa-core --example maxsim_rerank -- <empty directory>`
measures 20,000 documents of 64 vectors, one candidate batch at a time, on two
cores of a 2.9 GHz Xeon with the files in memory (median ms):

| Candidates × query vectors | `uint8` | 4 bits | 2 bits | 1 bit |
| --- | ---: | ---: | ---: | ---: |
| 100 × 14 | 0.94 | 0.83 | 0.45 | 0.40 |
| 100 × 32 | 1.18 | 0.85 | 0.74 | 0.71 |
| 100 × 64 | 2.07 | 1.44 | 1.34 | 1.29 |
| 1,000 × 14 | 7.08 | 4.71 | 4.08 | 4.12 |
