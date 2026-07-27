---
license: mit
language:
- en
tags:
- information-retrieval
- mteb
- sentence-transformers
- scientific-retrieval
---

# BGE Small Structural Separator

This repository contains the reference artifact and training code for the
**Shared Structural Separator Field Encoder** (research ID H216), a non-fusion
first-stage retriever built from `BAAI/bge-small-en-v1.5`.

The model learns one 384-value vocabulary row. It inserts that shared separator
before a visible title and before every punctuation-delimited document sentence,
runs one frozen contextual encoder pass, and stores one normalized vector. The
query is the exact no-instruction BGE vector. Matching is one all-document
cosine search. See [ALGORITHM.md](ALGORITHM.md) for the complete definition and
non-fusion certificate.

For a self-contained explanation of the motivation, novelty, training
objective, controlled evaluation, falsification result, and related work, see
[METHOD_CARD.md](METHOD_CARD.md). There is no archival paper for this release;
the method card is the public technical note for the implementation.

## Artifacts

| File | Purpose | SHA-256 |
| --- | --- | --- |
| `artifacts/separator_row.pt` | Learned `[unused2]` row and token identity | `3c8e7babb89cdf530c311935d143841513bceb7922b51534bcc9c5b5c6d80083` |
| `artifacts/training_manifest.json` | Training protocol, invariants, and pair fingerprints | `7c052cf792fa468fd2e9cf42a289dd906c8fa2f2619371428425c69d961da63b` |

The base encoder is not duplicated here. Load the immutable base revision in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md), verify the artifact hash, and replace
only vocabulary row 3.

## Inference

```python
from structural_separator import StructuralSeparatorEncoder

encoder = StructuralSeparatorEncoder(device="cpu")
query_vectors = encoder.encode_queries(["What evidence supports the claim?"])
document_vectors = encoder.encode_documents(
    [
        {
            "title": "Study title",
            "text": "The first finding. The second finding.",
        }
    ]
)
scores = query_vectors @ document_vectors.T
```

Both outputs are normalized 384-dimensional float32 vectors. Retrieval is one
cosine over all document vectors; the package does not add a fusion, routing,
reranking, or candidate-frontier layer.

## Current full-task evidence

All values below are official MTEB 2.18.1 NDCG@10. The control is the same base
encoder, no query instruction, one title-plus-text document vector, and one
cosine. No benchmark labels were used for training or selection.

| Task | Structural separator | Plain BGE control | Delta |
| --- | ---: | ---: | ---: |
| SciFact | 0.72081 | 0.72000 | +0.00081 |
| NFCorpus | 0.35474 | 0.33708 | +0.01766 |
| FiQA2018 | 0.38367 | 0.38483 | -0.00116 |
| SCIDOCS | 0.21257 | 0.19726 | +0.01531 |
| ArguAna | 0.61278 | 0.59499 | +0.01779 |
| TRECCOVID | 0.72880 | 0.66596 | +0.06284 |
| QuoraRetrieval | 0.88742 | 0.88786 | -0.00044 |
| DBPedia | 0.37854 | 0.38971 | -0.01117 |
| Eight-task macro | 0.534916 | 0.522211 | +0.012705 |

The frozen eight-task gate passes. Macro deltas are also positive for MAP@100
(+0.005841), Recall@100 (+0.005149), and Recall@1000 (+0.006207), with five
NDCG@10 task wins. The bounded claim is a learned document-side structural
separator adaptation within the dense bi-encoder family, not a replacement for
all dense retrieval methods.

### Frozen English-v2 Retrieval extension

After the BEIR8 decision, six missing official `MTEB(eng, v2)` Retrieval tasks
were preregistered and run in one command for H216, followed by the exact same
six-task plain-BGE control. No intermediate stopping or tuning was allowed.

| Task | Structural separator | Plain BGE control | Delta |
| --- | ---: | ---: | ---: |
| CQADupstackGamingRetrieval | 0.55595 | 0.54502 | +0.01093 |
| CQADupstackUnixRetrieval | 0.36641 | 0.36261 | +0.00380 |
| ClimateFEVERHardNegatives | 0.24971 | 0.28700 | -0.03729 |
| FEVERHardNegatives | 0.83260 | 0.85164 | -0.01904 |
| HotpotQAHardNegatives | 0.68712 | 0.70091 | -0.01379 |
| Touche2020Retrieval.v3 | 0.54798 | 0.55882 | -0.01084 |
| Six-task extension macro | 0.539962 | 0.551000 | -0.011038 |
| Official ten-task macro | 0.517759 | 0.514904 | +0.002855 |

The preregistered broad-support condition fails: H216 wins two of the six new
tasks, and all four extension macro metrics are negative (NDCG@10 -0.011038,
MAP@100 -0.005982, Recall@100 -0.004165, Recall@1000 -0.004032). Across all ten
official English-v2 Retrieval tasks, H216 is slightly positive on all four macro
metrics, but this does not rescue a broad-transfer claim. The innovation claim
remains bounded to the separate BEIR8 structure-native evidence above.

## Training and exposure disclosure

Training uses 4,096 citation-context/abstract pairs selected deterministically
from the public S2ORC derivative identified in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
The artifact was trained once with no validation selection, benchmark training,
negative mining, or post-training tuning.

Across the eight completed full tasks, exact benchmark-query and complete
serialized-document overlap are zero. Corpus-only text exposures are retained
and disclosed by task rather than removed: six on TREC-COVID and six across the
four-task SciFact/NFCorpus/FiQA/SCIDOCS evaluation history; DBPedia has zero
exact text exposure. The model never receives qrels and does not change
inference when an exposure is disclosed.

## Limitations

- Input length is limited to 512 tokens; late document evidence may be truncated.
- FiQA2018, QuoraRetrieval, DBPedia, ClimateFEVERHardNegatives,
  FEVERHardNegatives, HotpotQAHardNegatives, and Touche2020Retrieval.v3 regress
  in NDCG@10 versus the same-encoder plain control. The preregistered six-task
  extension macro also regresses, so broad unseen-task superiority is falsified.
- Document encoding is slower than plain BGE because boundary-aware tokenization
  creates a different contextual input, although the index stores the same one
  float32 vector per document. Full DBPedia took 10:32:13 versus 7:00:37 for the
  control, a 1.50x wall-time ratio. The six-task English-v2 extension took
  4:37:35 versus 3:42:00, a 1.25x ratio.
- The released representation is English-only and inherits the base model's
  limitations.
- S2ORC source text remains governed by its upstream dataset and paper licenses;
  this repository publishes the deterministic selection procedure and hashes.

## License

The code and learned separator artifact are released under MIT. The BGE base
model is MIT-licensed by FlagEmbedding. Upstream S2ORC data terms continue to
apply to the source training texts.
