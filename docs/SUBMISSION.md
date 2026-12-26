# Submission status and what is still needed

Checked on the NIDDK Challenge Management Platform, 2026-12-23, signed in as Alex.

## Registration: done
All four SPARK tasks show **REGISTRATION SUBMITTED** for Alex: PubMed/PMC Task 1 (challenge 166), PubMed/PMC Task 2 (challenge 199), and dbGaP Tasks 1 and 2.
Registration closes 2027-01-01 22:59 ET, so nothing more is needed there.

## Official timeline (portal, both PubMed/PMC tasks)
| When (ET) | What |
|---|---|
| 2027-01-14 23:00 | "Challenge Starts": the **Submit Solution** button is disabled until then |
| **2027-01-15** | Docker image(s), system description and docs, plus a GitHub/Docker repo link. All artifacts must be dated on or before 01-15; hashes may be requested |
| 2027-01-18 | Evaluation questions released (~1,000 per task) |
| **2027-01-31 22:59** | JSONL responses due. At most **3 submissions per task** |
| 2027-03-30 | Results |

The NIH page says the initial submission does not require the executable image, source or large artifacts; those are requested during evaluation. The portal will also publish a **mandatory validation script** (run locally, and on the challenge AWS base image) before submission. It is not out yet.

## Formats implemented (from the official sample files)
- Task 1: `{"metadata": {team_id, submission_id, info_need_id, info_need}, "response": ["PMID: n", ...]}`, up to 5 items; `[]` = unanswerable.
- Task 2: `{"metadata": {...}, "response_str": "... [1] ...\nReferences\n[1] ...", "sentences": [{"sentence1": {"text", "supported_citations": ["1"]}}], "references": [{"reference_id", "ref_excerpt", "record_id": "PMID: n"}]}`; `"response_str": "Unanswerable"` for unanswerable questions.

## Blockers / decisions for Alex
1. **Portal submission opens 01-14 and questions arrive 01-18**, so today the only submittable thing is the system. The build session prepares the 01-15 package (image tarball + description + hashes) and runs the 01-18 questions.
2. **GitHub repo link: done.** https://github.com/AlexRosen23/spark-pubmed is public (Alex's OK, 2026-12-24), MIT licence. Before it went public, the history was rewritten without the official PDFs, the registrant-only sample questions or the PubMed seed records. Those stay local only.
3. **Team ID.** The submission `team_id` value is assigned or shown on the platform after the challenge starts. Until then runs use `TEAM_ID`.
4. **Hardware disclosure.** CPU-only figures are in README → Resources.
5. Two official PDFs (*Task 2 Description and Evaluation*, *Challenge FAQ*) could not be saved automatically, because Chrome blocked the repeated downloads. Alex can drop them into `docs/official/` (local only, ignored by git). The guidelines and both sample files are saved and were used.

## Build and local scores (2026-12-24)
- Corpus: all 1,306 baseline files ingested (39.2M PMIDs, 19 GB of framed zstd shards). BM25 index 12 GB, plus `lookup.npz` and in-corpus citation counts (`cites.npy`). On disk in `~/Development/spark-pubmed-data`, because OrbStack cannot bind-mount anything under `~/Desktop`.
- Image `spark-pubmed:dev` (12-23 build), with the MedCPT models and the Qwen3.5-4B GGUF bundled. **The offline self-test (`--network none`) PASSED.**
- Task 1 MRR@5 (`scripts/eval_dev.sh`, cached LLM hints):

| version | 6 official samples | 40 landmark dev q | notes |
|---|---|---|---|
| v1 | 0.000 | 0.707 | cross-encoder dominated; the gold was often never retrieved |
| v2 | 0.083 | 0.763 | sigmoid CE, citation-prior channel, impact/meta-title penalty |
| v3 | 0.375 | 0.883 | + rare-term AND channels sorted by citations |
| v3 + CE weighting | 0.375 | 0.900 | cross-encoder weight ×8 when the request isn't for a landmark/first/impact paper (cached features) |

  The landmark set leans toward famous papers. `data/dev/task1_synth.jsonl` has 120 LLM-written questions over four citation tiers (500+, 100-500, 20-100, <20) as a fairer check.
- Synthetic Task 1 set (LLM-written questions from 120 papers in four citation tiers): v3 MRR 0.865 on the first 108 (a Mac reboot stopped that run), by tier 500+ 0.861, 100-500 0.958, 20-100 0.878, <20 0.694. With CE weighting, all 120: 0.910, by tier 0.917 / 0.975 / 0.925 / 0.825.
- Task 2 on the 6 official samples (v1): 0 format errors, mean 57 words; gold-citation recall 0.17. Each sample lists only 2 gold PMIDs, so recall against them is only a rough proxy for nugget recall. v3 adds a stronger recency prior, since the sample gold references are mostly 2019-2026.
- **Held-out Task 2 retrieval check (2026-12-25).** 40 questions from 2025 systematic reviews in the newest 6 shards (`python -m spark.devset sample-t2`, no LLM), plus the 6 samples. Score = gold papers in the top 12 / min(12, gold), averaged. The rule was fixed before the run: a change is kept only if held-out improves and dev does not drop. Tried: an extra BM25 channel restricted to papers from 2019 on (the samples' gold is mostly recent). Measured at commit `2aca1ed` (`--diag 0.08:0,0.08:2019,0.15:0,0.15:2019`):

| config | dev (6) | held-out (40) |
|---|---|---|
| recency 0.08, no recent channel (baseline) | 0.333 | 0.106 |
| recency 0.08 + recent channel from 2019 | 0.333 | 0.096 |
| recency 0.15, no recent channel (info only) | 0.333 | 0.109 |
| recency 0.15 + recent channel (info only) | 0.333 | 0.100 |

  The recent channel lost on held-out (-0.010) and was removed. Recency 0.15 was set beforehand as information only, and +0.003 on 40 questions is noise, so 0.08 stays.
- **Pool merge (2026-12-26).** The rebuilt image after that change scored dev 0.250, held-out 0.077. The only code difference from the experiment's baseline was the pool merge: there, a paper both BM25 queries find was ranked by the keyword query's score; main ranked it by the question query's. Same rule, fixed before the run; both merges in one process with the same keywords (`--diag 0.08 --diag-merges q,kw`):

| pool merge | dev (6) | held-out (40) |
|---|---|---|
| question query's score (before) | 0.250 | 0.077 |
| keyword query's score (adopted) | 0.333 | 0.106 |

  Both rows match the earlier separate runs exactly, so the runs are deterministic (temperature 0, seed 7). The keyword merge is the default from 2026-12-26 (`--merge`, env `SPARK_T2_MERGE`).
- **Image rebuilt 2026-12-26** from `main` `ead78d5` (bi-encoders removed, keyword merge): 9.4 GB, down from 11.1 GB. Offline self-test PASSED. Task 2 on the 6 samples, scored the same way as the 12-24 image: 0 format errors (same), mean 64 words (was 53), gold-citation recall 0.167 (same), citation precision 0.067 (same).
- Speed under the current machine load (~70 load average, 6 LLM threads): LLM hints ~40 s, Task 1 ~30-60 s per question, Task 2 ~45 s per question. 1,000 questions per task fits easily in the 01-18 → 01-31 window.
- Image rebuilt 12-24 afternoon (`spark-pubmed:dev`, 11.1 GB, all current code). Offline self-test (`--network none`) PASSED in 77 s with the LLM on. Task 2 on the 6 samples with the baked image: 0 format errors, mean 53 words, gold-citation recall 0.167. A PMID cited twice with different excerpts gets two reference numbers, as the official guidelines require (example 6, "Repeated Citations with Different Excerpts").

## Final checklist before any portal submission
Submit only when every row is ✅. Rows marked ⏳ cannot pass before the portal opens.

| # | Check | How | Status |
|---|---|---|---|
| 1 | Unit tests pass | `scripts/test` | ✅ 2026-12-25, 14 passed |
| 2 | **Offline container check:** image built from `main` HEAD runs both tasks with all networking off and passes its self-test | `docker build -t spark-pubmed:dev .` then `docker run --rm --network none -v <index>:/data/index:ro -v <corpus>:/data/corpus:ro spark-pubmed:dev selftest` | ✅ 2026-12-26: image `9bea6398…` from `main` `ead78d5`, self-test PASSED in 78 s with the LLM on (rerun after every image rebuild) |
| 3 | Dev evals logged, 0 Task 2 format errors | `scripts/eval_dev.sh` (via `docker_task.sh`) | ✅ 2026-12-26 (Task 1 tables above; Task 2 on the 6 samples with the baked image: 0 format errors) |
| 4 | System description, AI-use statement and hashes match the code and the image | `docs/SYSTEM_DESCRIPTION.md`, `docs/HASHES.md` | ✅ 2026-12-26: claims re-checked against the code, data and commit trailers; model hashes match the files in the image |
| 5 | Public repo clean: gitleaks over all history, no data files, MIT licence | `gitleaks git`, `git log --all --name-only` | ✅ 2026-12-24 |
| 6 | Portal open: **Submit Solution** enabled | portal, after 2027-01-14 23:00 ET | ⏳ |
| 7 | `team_id` from the portal set in `SPARK_TEAM_ID` | portal | ⏳ |
| 8 | Official validation script passes on both JSONL files | script not yet published | ⏳ |
| 9 | 01-15 package: image tarball + its sha256, system description, repo link | `docker save`, `shasum -a 256` | ⏳ (after 6) |
| 10 | Evaluation questions run, validated, each task under its 3-submission limit | after 2027-01-18; due 01-31 22:59 ET | ⏳ |
