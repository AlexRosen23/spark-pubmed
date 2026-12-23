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
5. Two official PDFs (*Task 2 Description and Evaluation*, *Challenge FAQ*) could not be saved automatically, because Chrome blocked the repeated downloads. Alex can drop them into `docs/official/`. The guidelines and both sample files are saved and were used.
