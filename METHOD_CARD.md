# Shared Structural Separator Field Encoder

This document is the publication-style method note for
`thu-nmrc/bge-small-structural-separator`. It makes the method, evidence, and
claim boundary understandable without reading the implementation or pull
request discussion. There is no archival paper for this release.

## Abstract

Dense bi-encoders normally serialize a document into one flat token sequence
before producing one indexed vector. This work tests a smaller intervention:
retain the same encoder, pooling rule, vector count, and cosine matcher, but
mark visible document fields and sentence starts with one shared learned token.
The resulting Shared Structural Separator Field Encoder learns only the 384
values of BGE-small vocabulary row 3 (`[unused2]`). Queries remain unchanged,
and every document still produces one normalized 384-dimensional vector.

On a frozen eight-task BEIR evaluation, the released representation improves
macro NDCG@10 by 0.012705 over a protocol-matched plain BGE control. A later
preregistered six-task English-v2 extension regresses by 0.011038 macro
NDCG@10. The supported claim is therefore narrow: a learned document-side
boundary marker can improve this frozen BEIR8 setting without fusion, routing,
reranking, multiple document vectors, or benchmark-label tuning. Broad
out-of-domain superiority is not claimed.

## Motivation

The standard dense-retrieval abstraction is attractive because it stores one
vector per document and uses one similarity score per query-document pair.
However, flattening a title and multiple sentences into ordinary text leaves
the encoder to infer every boundary from punctuation and position alone.
Scientific retrieval makes this especially visible: titles, claims, evidence,
and citation contexts have different discourse roles even when they share a
single indexed representation.

Prior scientific document encoders such as
[SPECTER](https://arxiv.org/abs/2004.07180) show that citation relationships are
a useful supervision signal for document-level representations. Dense passage
retrieval demonstrates the efficiency of one-vector dual encoders, while
[BEIR](https://arxiv.org/abs/2104.08663) shows that zero-shot generalization
remains difficult across heterogeneous retrieval tasks. The question here is
not whether to add a second retriever or a more expensive interaction layer. It
is whether a minimal learned structural input can alter the document
representation while preserving the original one-vector retrieval contract.

## Method

The frozen backbone is `BAAI/bge-small-en-v1.5` at revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. For an optional title `t` and
punctuation-delimited sentences `s_1 ... s_n`, the document input is:

```text
[CLS] [unused2] t [unused2] s_1 ... [unused2] s_n [SEP]
```

The same `[unused2]` embedding is reused at every visible segment start. The
backbone, tokenizer, positional embeddings, attention, CLS pooling, and all
other vocabulary rows are frozen. The marked document is encoded once and its
contextualized CLS state is L2-normalized:

```text
D(d) = normalize(BGE(separator_serialize(d))[CLS])
```

The query path is exactly the no-instruction BGE path:

```text
Q(q) = normalize(BGE(q)[CLS])
```

Retrieval uses one score:

```text
score(q, d) = Q(q) dot D(d)
```

The method contract is one float32 row per document and one cosine per
query-document pair. The MTEB registration uses the standard `EncoderProtocol`,
so MTEB owns caching, search blocking, top-k selection, and reranking. The
frozen research results use exact all-document scoring; their execution
schedule and tie handling are recorded separately in
[ALGORITHM.md](ALGORITHM.md).

## What Is New

The intervention belongs to the document representation itself:

1. **Shared structural field token.** One learned vocabulary row marks both the
   title boundary and sentence boundaries inside a single contextual encoding.
2. **Capacity-controlled adaptation.** Only 384 scalar values are learned. This
   isolates the effect from full-backbone fine-tuning or added projection
   layers.
3. **Asymmetric preservation.** The query encoder and query text are unchanged;
   only the indexed document serialization changes.
4. **Native one-vector retrieval.** The method defines its own document
   representation and retains one vector, one cosine, and one index row per
   document.

This is not rank fusion, score fusion, query or corpus routing, late
interaction, chunk voting, generated expansion, or protected-frontier
reranking. It consumes no scores or rankings from another retriever.

## Training

Training uses the first 4,096 unique, nonempty citation-context/abstract pairs
from the pinned `sentence-transformers/s2orc` source. Citation contexts are
encoded through the unchanged query path; abstracts use the marked document
path. Only `[unused2]` is trainable.

The fixed objective is the equal mean of:

1. symmetric citation-to-structured-abstract InfoNCE at temperature 0.05; and
2. RMS distance between the marked-document and frozen plain-document Gram
   matrices in each logical batch.

The first term supplies retrieval supervision. The second constrains the
adaptation from arbitrarily rewriting document-document geometry. Training is
one AdamW epoch with learning rate 0.01, no weight decay, logical batch 64,
gradient-cache microbatch 4, and seed 216. There is no validation selection,
hard-negative mining, benchmark training, or post-training parameter sweep.

The immutable data identity, pair fingerprints, artifact hashes, and commands
are documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Evaluation Design

The primary control uses the same pinned BGE-small encoder, unchanged
no-instruction queries, one title-plus-body document vector, the same maximum
length, and the same exact cosine search. The separator is the controlled
representation change. No benchmark labels were used for training or model
selection.

All values below are official MTEB 2.18.1 NDCG@10.

| Task | Structural separator | Plain BGE | Delta |
| --- | ---: | ---: | ---: |
| SciFact | 0.72081 | 0.72000 | +0.00081 |
| NFCorpus | 0.35474 | 0.33708 | +0.01766 |
| FiQA2018 | 0.38367 | 0.38483 | -0.00116 |
| SCIDOCS | 0.21257 | 0.19726 | +0.01531 |
| ArguAna | 0.61278 | 0.59499 | +0.01779 |
| TRECCOVID | 0.72880 | 0.66596 | +0.06284 |
| QuoraRetrieval | 0.88742 | 0.88786 | -0.00044 |
| DBPedia | 0.37854 | 0.38971 | -0.01117 |
| **Eight-task macro** | **0.534916** | **0.522211** | **+0.012705** |

The same comparison is positive on MAP@100 (+0.005841), Recall@100
(+0.005149), and Recall@1000 (+0.006207). Five of eight tasks improve on
NDCG@10.

## Falsification Result

After the BEIR8 decision, six missing official `MTEB(eng, v2)` Retrieval tasks
were preregistered and run without intermediate tuning. The structural model
wins two tasks, but the six-task macro deltas are negative:

| Metric | Six-task extension delta |
| --- | ---: |
| NDCG@10 | -0.011038 |
| MAP@100 | -0.005982 |
| Recall@100 | -0.004165 |
| Recall@1000 | -0.004032 |

This rejects a broad-transfer claim. Across the ten official English-v2
Retrieval tasks shared by both runs, the NDCG@10 macro delta is +0.002855, but
that aggregate does not override the preregistered extension failure.

## Cost and Limitations

- The maximum input length is 512 tokens, so late evidence can be truncated.
- Boundary-aware tokenization makes document encoding slower. Full DBPedia took
  1.50x the plain-control wall time; the six-task extension took 1.25x.
- The index size and online matching cost are unchanged: one 384-dimensional
  float32 vector and one cosine per document.
- Seven evaluated tasks regress in NDCG@10, including four hard-negative
  extension tasks.
- The model is English-only and inherits BGE-small's representation limits.
- Training uses citation supervision from S2ORC, so the result does not isolate
  whether the benefit comes from generic discourse boundaries, scientific
  citation structure, or their interaction.
- Exact query and complete serialized-document overlap checks are zero, but a
  small disclosed amount of corpus-only text exposure remains.

## Reproduction and Inspection

- [README.md](README.md): installation, inference, results, and disclosure
- [ALGORITHM.md](ALGORITHM.md): executable retrieval and non-fusion definition
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): immutable inputs and rebuild commands
- `training/`: deterministic data preparation and one-row training code
- `artifacts/training_manifest.json`: pair identities and training invariants
- `artifacts/separator_row.pt`: the learned 384-value row
- [Hugging Face checkpoint](https://huggingface.co/thu-nmrc/bge-small-structural-separator):
  complete standard Transformers files for the released model

## Related Work

- Karpukhin et al.,
  [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906),
  establishes the practical one-vector dual-encoder retrieval pattern retained
  here.
- Cohan et al., [SPECTER: Document-level Representation Learning using
  Citation-informed Transformers](https://arxiv.org/abs/2004.07180),
  motivates citation supervision for scientific document representations.
- Thakur et al., [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of
  Information Retrieval Models](https://arxiv.org/abs/2104.08663),
  provides the heterogeneous evaluation setting and highlights the
  generalization gap addressed by bounded retrieval claims.
- Xiao et al.,
  [C-Pack: Packaged Resources To Advance General Chinese Embedding](https://arxiv.org/abs/2309.07597),
  documents the BGE model family from which the frozen backbone is taken.

## Claim

The evidence supports the following statement:

> With a frozen BGE-small backbone and a protocol-matched plain control,
> learning one shared 384-value document-boundary token improves macro
> retrieval quality on the frozen BEIR8 evaluation while preserving one-vector
> exact-cosine retrieval.

It does not support the statement that the method universally improves BGE or
generalizes positively to all unseen retrieval tasks.
