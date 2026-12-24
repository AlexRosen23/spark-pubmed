# System description: SPARK PubMed/PMC, Tasks 1 and 2

The required disclosures (architecture, components, models, data sources, heuristics, adaptations and resources) follow the order of the challenge's submission requirements.

## 1. Architecture

There is one container image per task. `spark-pubmed-task1` and `spark-pubmed-task2` are built from the same Dockerfile with a different default task. Everything runs on a single node, on CPU only. There are no network calls at run time: the LLM server listens only on 127.0.0.1 inside the container.

```
questions.jsonl ──> [query analysis] ──> [BM25 channels] ──RRF──> [MedCPT cross-encoder + features] ──> Task 1 ranked PMIDs
                         │                                                    │
                    llama-server (Qwen3.5-4B, local)                          └──> Task 2 evidence sentences
                         └──────────────────────────────> [grounded synthesis] ─> [citation checker] ─> Task 2 JSONL
```

### Components
| Component | What it does | Implementation |
|---|---|---|
| Corpus store | SPARK PubMed baseline records (pmid, title, abstract, year, journal, publication types, MeSH, keywords, authors, PMCID, reference PMIDs), as framed zstd JSONL shards with a pmid → (shard, frame) lookup | `spark.ingest`, `spark.search.DocStore` |
| Lexical index | BM25 over title (boost 2), abstract, MeSH + keywords (0.6), authors and journal; English stemming; year filters | tantivy 0.27 (`spark.index_build`) |
| Citation prior | In-corpus citation counts from the baseline's own PubMed `ReferenceList` data | `spark.index_build finalize` → `cites.npy` |
| Reranker | MedCPT Cross-Encoder scores (question, title + abstract) | `spark.rerank.CrossEncoder` |
| Dense bi-encoder | MedCPT Query/Article encoders (available for hybrid scoring) | `spark.rerank.BiEncoder` |
| LLM | Task 1: guessed bibliographic records, keyword query, 2-sentence HyDE abstract. Task 2: keyword query and the synthesis (constrained to numbered evidence) | llama.cpp `llama-server`, Qwen3.5-4B Q4_K_M GGUF |
| Citation checker (Task 2) | Each answer sentence must share ≥35% of its content words with every excerpt it cites. Failing citations are dropped, unsupported sentences removed, references renumbered by first use, and excerpts kept verbatim | `spark.task2.Task2.check` |

### Task 1 scoring
The final score is a linear combination of features, with weights in `spark.task1.DEFAULT_W`, tuned on a local dev set:

- MedCPT cross-encoder logit;
- RRF over the BM25 channels;
- best title similarity to an LLM-guessed record, plus author and year agreement with it;
- log(1 + in-corpus citations), weighted up for "landmark / first / discovery" requests;
- a penalty for reviews when the request is not for a review, and for comments, errata, letters and news;
- a bonus for trial publication types when the request is about a trial or an approval;
- a bonus for the earliest of the strongest matches when the request asks for a "first" report.

The output is the top 5 PMIDs.

### Task 2 output
Responses are 2–5 sentences of prose, each sentence citing 1–3 references. Every reference holds a verbatim abstract excerpt and `PMID: n`. Where the retrieved evidence disagrees, the model is instructed to say so and attribute each finding. If nothing relevant is retrieved, the response is `"Unanswerable"`.

## 2. Models and licences
| Model | Source | Licence | Size | Use |
|---|---|---|---|---|
| MedCPT-Cross-Encoder | huggingface.co/ncbi/MedCPT-Cross-Encoder | public domain (NCBI/NLM) | 0.44 GB | rerank |
| MedCPT-Query-Encoder / Article-Encoder | huggingface.co/ncbi | public domain | 2 × 0.44 GB | dense scoring |
| Qwen3.5-4B (Q4_K_M GGUF) | huggingface.co/ggml-org/Qwen3.5-4B-GGUF (base: Qwen/Qwen3.5-4B) | Apache-2.0 | 3.0 GB | hints and synthesis |

All models are used **as released**: no fine-tuning, RLHF or other post-training. SHA-256 sums are in `models/SHA256SUMS`.

## 3. Data sources
- SPARK PubMed baseline: `https://ftp.ncbi.nlm.nih.gov/pubmed/.pubmed-spark/` (1,306 files, md5-verified).
- No third-party datasets are used at run time.
- Local development used the official sample questions plus a hand-written list of well-known papers. These are kept in `data/` and are not in the image, and they are used only to tune a handful of feature weights.
- PMC full text is not used in this version, so all citations are PMIDs with abstract excerpts.

## 4. Software
Python 3.12, PyTorch 2.16 (CPU), transformers 5.27, tantivy 0.27, zstandard and numpy. llama.cpp comes from the official `ghcr.io/ggml-org/llama.cpp:server` image (MIT).

## 5. Deployment and resources
See the README sections "Commands" and "Resources". The image needs `/data/index` (~10 GB) and `/data/corpus` (~22 GB) mounted read-only, or the `-full` image variant with both baked in. 4–8 vCPU and 8 GB RAM are enough, and no GPU is needed.
