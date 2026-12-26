# System description: SPARK PubMed/PMC, Tasks 1 and 2

The required disclosures (architecture, components, models, data sources, heuristics, adaptations and resources) follow the order of the challenge's submission requirements. Section 6 states exactly where AI was and was not used.

## 1. Architecture

One Docker image serves both tasks (`python -m spark.cli task1 …` or `task2 …`). The Dockerfile also takes a `TASK` build argument, so per-task tags such as `spark-pubmed-task1` can be built from it. Everything runs on a single node, on CPU only. There are no network calls at run time: the LLM server listens only on 127.0.0.1 inside the container, and every local run uses `docker run --network none`.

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
| Lexical index | BM25 over title (boost 2), abstract (1), MeSH + keywords (0.6), authors (1.5) and journal (0.5); English stemming on title, abstract and MeSH; year filters | tantivy 0.27 (`spark.index_build`) |
| Citation prior | In-corpus citation counts from the baseline's own PubMed `ReferenceList` data | `spark.index_build finalize` → `cites.npy` |
| Reranker | MedCPT Cross-Encoder scores (question, title + abstract), and (question, sentence) for Task 2 evidence | `spark.rerank.CrossEncoder` |
| LLM | Task 1: guessed bibliographic records, a keyword query and a 2-sentence HyDE abstract. Task 2: a keyword query and the synthesis, constrained to numbered evidence | llama.cpp `llama-server`, Qwen3.5-4B Q4_K_M GGUF |
| Citation checker (Task 2) | Each answer sentence must share ≥35% of its content words with every excerpt it cites. Failing citations are dropped, unsupported sentences removed, references renumbered by first use, and excerpts kept verbatim | `spark.task2.Task2.check` |

### Task 1 retrieval and scoring
Candidates come from BM25 channels fused by weighted reciprocal-rank fusion (RRF):

- the cleaned question (all fields, and title only);
- the LLM keyword query and the LLM's 2-sentence HyDE abstract;
- each LLM-guessed title, alone and with the guessed first author;
- a citation-prior channel: a wide BM25 pull re-sorted by BM25 × (1 + 0.15 · log(1 + in-corpus citations));
- rare-term channels: papers containing all of the 3, 2 or 1 rarest request terms, most-cited first.

The head is reranked with the MedCPT cross-encoder. The final score is a linear combination of features, with weights in `spark.task1.DEFAULT_W`, set on the local dev sets (section 3):

- the cross-encoder logit and its sigmoid. The logit's weight rises from 0.3 to 2.4 (`PLAIN_W`) when the request does not ask for a landmark, first, discovery or impact paper;
- the RRF score, and 1/rank in the rare-term channels;
- best title similarity to an LLM-guessed record, plus author and year agreement with it;
- log(1 + in-corpus citations), weighted up for landmark or first requests, and a bonus for the earliest strong match when the request asks for a "first" report;
- penalties for reviews when the request is not for a review; for comments, errata, letters and news; for records with no abstract; and for prize, perspective or guideline titles on impact requests;
- a bonus for trial publication types when the request is about a trial or an approval.

The output is the top 5 PMIDs.

### Task 2 output
Retrieval pools the top 150 BM25 hits for the question and for the LLM keyword query (a paper both find is ranked by the keyword query's score; retracted papers and records without an abstract are dropped). The 80 best by BM25 are reranked with the cross-encoder, adjusted for publication type (a review penalty unless the question asks for reviews, a larger one for comments, editorials, letters and news) and a recency bonus of 0.08 per year around 2018, capped at ±8 years, because the curation guidelines ask for "the most recent, highest-quality evidence". The top 12 papers supply the evidence.

Each response has 2–5 sentences of prose, and each sentence cites 1–3 references. Every reference holds a verbatim abstract excerpt and `PMID: n`. A source cited again with a different excerpt gets a new reference number, as the guidelines' example 6 shows. Where the retrieved evidence disagrees, the model is told to say so and attribute each finding. If nothing relevant is retrieved, the response is `"Unanswerable"`.

## 2. Models and licences
| Model | Source | Licence | Size | Use |
|---|---|---|---|---|
| MedCPT-Cross-Encoder | huggingface.co/ncbi/MedCPT-Cross-Encoder | public domain (NCBI/NLM) | 0.42 GB | rerank (Tasks 1 and 2) |
| Qwen3.5-4B (Q4_K_M GGUF) | huggingface.co/ggml-org/Qwen3.5-4B-GGUF (base: Qwen/Qwen3.5-4B) | Apache-2.0 | 3.0 GB | hints, keyword queries and synthesis |

Both models are used **as released**, with no fine-tuning, RLHF or other post-training. SHA-256 sums of every bundled model file are in `docs/HASHES.md`.

## 3. Data sources
- **SPARK PubMed baseline:** `https://ftp.ncbi.nlm.nih.gov/pubmed/.pubmed-spark/`, 1,306 files, md5-verified. This is the only data the system reads at run time.
- No third-party datasets are used.
- PMC full text is not used in this version, so all citations are PMIDs with abstract excerpts.
- **Local development** used four question sets. None is in the image, and the official sample files and seed records are kept out of the public repository:
  - the official sample questions (6 per task), for formats and a sanity score;
  - 40 held-out Task 2 questions built with no LLM from 2025 systematic reviews and meta-analyses in the newest 6 baseline files (`spark.devset sample-t2`): the question comes from the review's title, the gold is the primary studies it cites that are in the corpus, and the review itself is excluded. They measure how many gold papers retrieval puts in the top 12 (`spark.task2 --diag`), and were used only to accept or reject a change;
  - 40 known-item questions about well-known papers (`data/dev/task1_landmarks.jsonl`), written with the AI coding assistant (section 6); gold PMIDs were resolved against the corpus;
  - 120 known-item questions (`data/dev/task1_synth.jsonl`) written by the bundled Qwen3.5-4B from 120 corpus records sampled across four citation tiers (`spark.devset sample-t1` / `write-t1`).

  These sets were used only to choose a handful of feature weights and settings.

## 4. Software
Python 3.12, PyTorch 2.16 (CPU), transformers 5.27, tantivy 0.27, zstandard 0.26 and numpy 2.5 (all pinned in `requirements.txt`). llama.cpp comes from the official `ghcr.io/ggml-org/llama.cpp:server` image (MIT).

## 5. Deployment and resources
See the README sections "Commands" and "Resources". The image (with both models) needs the BM25 index (`/data/index`, 12 GB) and the corpus shards (`/data/corpus`, 19 GB) mounted read-only. These are built from the baseline with `spark.cli ingest`, `index` and `finalize`. 4–8 vCPU and 8 GB RAM are enough, and no GPU is needed.

## 6. Use of AI
**In the submitted system**, the only AI models are the two open-weight models in section 2, bundled in the image and run locally. The system calls no hosted or proprietary model and makes no network calls at run time.

**In development**, Anthropic's Claude Code (model: Claude Opus 5.5; every commit in the history names Claude as co-author) was used as a coding assistant, directed and reviewed by the entrant. It wrote and edited the source code, tests, scripts and documentation, ran the local evaluations, and drafted the 40 landmark dev questions. Claude is not part of the system, is not in the image, and is not called at run time.

**Elsewhere**, the bundled Qwen3.5-4B wrote the 120 synthetic dev questions and the cached Task 1 hints used for local tuning. No AI was used to create, edit or extract any challenge question or reference response. The evaluation questions are not released yet, and the official samples were used as published. The submitted response files will be the unedited output of the container.
