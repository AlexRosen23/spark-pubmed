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
2. **GitHub repo link.** The rules want a GitHub/Docker repo link for reproduction. The repo `AlexRosen23/spark-pubmed` is **private**. Before 01-15, Alex decides between making it public and sharing it with the organizers on request. Making a repo public needs his OK.
3. **Team ID.** The submission `team_id` value is assigned or shown on the platform after the challenge starts. Until then runs use `TEAM_ID`.
4. **Hardware disclosure.** CPU-only figures are in README → Resources.
5. Two official PDFs (*Task 2 Description and Evaluation*, *Challenge FAQ*) could not be saved automatically, because Chrome blocked the repeated downloads. Alex can drop them into `docs/official/` (local only, ignored by git). The guidelines and both sample files are saved and were used.

## Build and local scores (2026-12-24)
- Corpus: all 1,306 baseline files ingested (39.2M PMIDs, 19 GB of framed zstd shards). BM25 index 12 GB, plus `lookup.npz` and in-corpus citation counts (`cites.npy`). On disk in `~/Development/spark-pubmed-data`, because OrbStack cannot bind-mount anything under `~/Desktop`.
- Image `spark-pubmed:dev`: 4.8 GB content, with MedCPT models and the Qwen3.5-4B GGUF bundled. **The offline self-test (`--network none`) PASSED.**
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
- Speed under the current machine load (~70 load average, 6 LLM threads): LLM hints ~40 s, Task 1 ~30-60 s per question, Task 2 ~45 s per question. 1,000 questions per task fits easily in the 01-18 → 01-31 window.
- Image rebuilt 12-24 afternoon (`spark-pubmed:dev`, 11.1 GB, all current code). Offline self-test (`--network none`) PASSED in 77 s with the LLM on. Task 2 on the 6 samples with the baked image: 0 format errors, mean 53 words, gold-citation recall 0.167. A PMID cited twice with different excerpts gets two reference numbers, as the official guidelines require (example 6, "Repeated Citations with Different Excerpts").
