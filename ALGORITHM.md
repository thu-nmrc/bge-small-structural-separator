# Shared Structural Separator Field Encoder

## Retrieval definition

The method changes the indexed document representation, not the retrieval
pipeline. It starts from `BAAI/bge-small-en-v1.5` at revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.

For a document with optional title `t` and punctuation-delimited sentences
`s_1 ... s_n`, the encoder input is:

```text
[CLS] [unused2] t [unused2] s_1 ... [unused2] s_n [SEP]
```

The same learned `[unused2]` row is used at every visible segment start. The
backbone, tokenizer, positions, attention, pooling, and every other vocabulary
row are frozen. The contextualized CLS state is L2-normalized and stored as one
384-dimensional float32 document vector.

A query is encoded once by the unchanged, no-instruction BGE path. Retrieval
ranks every document by the single cosine:

```text
score(q, d) = normalize(BGE(q))[CLS] dot normalize(BGE(separator_serialize(d)))[CLS]
```

The method contract is one float32 row per document and one cosine per
query-document pair. The MTEB registration exposes the standard
`EncoderProtocol`; MTEB owns caching, corpus blocking, top-k selection, and
reranking through its standard wrappers. These execution choices are not model
parameters and do not change the representation or matching function.

The frozen research evaluation used fixed 4,096-document encoding chunks, model
batch 64, query blocks of 64, document score blocks of 65,536, and document-ID
tie ordering. Those settings document how the published result files were
produced; they are not requirements imposed by the released encoder.

## Training definition

Only the 384 values in vocabulary row 3 (`[unused2]`) are trainable. Training
uses the first 4,096 unique nonempty normalized pairs from the
`abstract-citation-pair` configuration of `sentence-transformers/s2orc` at
revision `8cfc394e83b2ebfcf38f90b508aea383df742439`.

The fixed objective is the equal mean of:

1. Symmetric citation-to-structured-abstract InfoNCE at temperature 0.05.
2. RMS error between the marked-document and frozen plain-document Gram
   matrices in each logical batch.

The optimizer is AdamW for one epoch, learning rate 0.01, no weight decay,
logical batch 64, exact gradient-cache microbatch 4, and seed 216. There is no
validation selection, negative mining, benchmark training, or post-training
tuning.

## Non-fusion certificate

- Query representations per query: 1
- Indexed vectors per document: 1
- Matching scores per query-document pair: 1 cosine
- Existing retriever scores consumed: no
- Rank or score fusion: no
- Corpus, query, or task routing: no
- Candidate frontier or reranking: no
- Generated expansion: no
- Dataset-name rules: no
- Corpus-statistic parameter switching: no
- Qrels or test labels available to the model: no

The repeated separator tokens are inputs to one contextual document encoding,
not independently scored chunks or retriever outputs.
