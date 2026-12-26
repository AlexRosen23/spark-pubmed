# SPARK PubMed

Entries for the **NIH/NLM SPARK PubMed/PMC Challenge**:

- **Task 1, Known-Item & Provenance Retrieval:** return up to 5 PMIDs for a natural-language request for one specific paper. Scored on MRR.
- **Task 2, Open-Ended Exploratory Information Needs:** a concise, cited, evidence-grounded synthesis. Scored on grounded nugget F1 plus conflict coverage.

The system runs **fully offline on CPU** inside one Docker image. It uses only open-weight models, all bundled in the image:

| Component | Model / tool | Licence |
|---|---|---|
| Lexical retrieval | BM25 via [tantivy](https://github.com/quickwit-oss/tantivy) over title, abstract, MeSH/keywords, authors and journal | MIT |
| Reranking | NCBI MedCPT Cross-Encoder | public domain (US Gov) |
| LLM (query hints, synthesis) | Qwen3.5-4B, GGUF Q4_K_M, served by llama.cpp `llama-server` | Apache-2.0 / MIT |
| Corpus | SPARK PubMed baseline (`ftp.ncbi.nlm.nih.gov/pubmed/.pubmed-spark/`, 1,306 files) | NLM terms |

## Architecture

```
               +-------------------- offline container --------------------+
question ----> | Task 1                                                    |
               |  LLM hints: guessed records (title/author/year), keywords, |
               |             2-sentence HyDE abstract                       |
               |  BM25 channels (question, title-only, keywords, HyDE,      |
               |             each guessed title [+author]) --RRF--> pool    |
               |  MedCPT cross-encoder on the head + features:              |
               |    title match to guesses, author/year match,              |
               |    log in-corpus citations (landmark intent),              |
               |    pub-type priors (review / comment penalties, trials)    |
               |  linear score -> top 5 PMIDs                               |
               |                                                            |
               | Task 2                                                     |
               |  BM25 (question + LLM keyword query) -> MedCPT rerank      |
               |  evidence = best abstract sentences (verbatim; <=2/paper)  |
               |  LLM writes <=5 sentences citing numbered evidence only    |
               |  citation checker: lexical support per (sentence, excerpt),|
               |    unsupported citations/sentences dropped, refs renumbered|
               +------------------------------------------------------------+
                  /data/index/bm25  (tantivy, ids only, 12 GB)
                  /data/corpus/pubmed (framed zstd JSONL shards = doc store, 19 GB)
```

Design notes:

- **Doc store = corpus shards.** Each shard is a run of independent zstd frames of 256 records. `lookup.npz` maps pmid to (shard, frame). The index stores no text, so the text is kept only once, in the compressed shards.
- **Citation prior.** `cites.npy` counts how often each PMID appears in the PubMed `ReferenceList`s of the baseline itself. There are no external citation data.
- **No hard-coded answers.** Nothing in the image maps questions to answers. The dev sets in `data/` are used only for local evaluation and weight tuning.

## Commands

On the Mac, everything that imports torch runs in the container, because the host's GPU guard blocks `torch.mps`.

```bash
# one-time: corpus + index (network needed; resumable)
PYTHONPATH=src .venv/bin/python -m spark.ingest --out corpus/pubmed --workers 4
scripts/build_index.sh                     # BM25 index + lookup + citation counts
scripts/fetch_models.sh                    # MedCPT + Qwen3.5-4B GGUF into ./models

# image
docker build -t spark-pubmed:dev .
docker run --rm --network none spark-pubmed:dev selftest

# runs (no network)
docker run --rm --network none -v $PWD/indexes:/data/index -v $PWD/corpus:/data/corpus -v $PWD/data:/data/in -v $PWD/runs:/data/out \
  spark-pubmed:dev task1 --questions /data/in/samples/task1_sample.jsonl --out /data/out/task1.jsonl --team-id TEAM --submission-id run1
docker run ... spark-pubmed:dev task2 --questions /data/in/questions_t2.jsonl --out /data/out/task2.jsonl
docker run ... spark-pubmed:dev validate --task 1 --run /data/out/task1.jsonl

# local metrics
PYTHONPATH=src .venv/bin/python -m spark.evaluate t1 --run runs/task1.jsonl --gold data/samples/task1_sample.jsonl
```

Unit tests (no torch needed): `scripts/test` (uv, Python 3.12; installs only pytest, tantivy, zstandard, numpy)

## Data not in this repository

The repository holds code, tests and dev questions written for this project. These stay local and are ignored by git:

- `corpus/`, `indexes/`: the SPARK PubMed corpus and the indexes built from it. Registered teams get the corpus from the NIDDK challenge platform.
- `data/samples/`: the official sample questions from the challenge platform. Put `task1_sample.jsonl` and `task2_sample_gold.jsonl` there to run the eval scripts.
- `docs/official/`: the challenge's description, guideline and FAQ PDFs, also from the platform.
- `data/dev/task1_synth_seed.jsonl`: sampled corpus records with abstracts. Rebuild it with `python -m spark.devset sample-t1`.

## Licence

MIT: see `LICENSE`. Models and libraries keep their own licences, listed in the table above.

## Resources

| | CPU | RAM | Disk | Time per question |
|---|---|---|---|---|
| Task 1 | 4-8 vCPU | ~6 GB (LLM 3.0 GB + MedCPT 0.4 GB + index mmap; estimate) | image (size pending rebuild) + index 12 GB + corpus 19 GB | 30-60 s measured on a loaded Mac (load average ~20-70) |
| Task 2 | 4-8 vCPU | ~6 GB (estimate) | same | 44-51 s per question measured on the same machine (278 s for the 6 samples) |

A GPU is not required. With one, llama.cpp `-ngl` and torch CUDA would cut the LLM time; that path is not tested.
