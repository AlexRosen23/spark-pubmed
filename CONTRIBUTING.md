# Contributing

- Branches: `feat/`, `fix/`, `chore/`, `docs/`; open a PR, never push to `main`.
- Unit tests (host, no torch): `scripts/test` (uv, Python 3.12; installs only pytest, tantivy, zstandard, numpy)
- Anything that loads models runs in the container: `docker build -t spark-pubmed:dev . && docker run --rm --network none spark-pubmed:dev selftest`
- On the author's machine, heavy jobs (docker builds, index builds) go through a local job-slot wrapper. `scripts/build_index.sh` uses it when present (`SPARK_SLOT_WRAPPER`, `SPARK_CPU_WRAPPER`) and otherwise runs commands directly.
- Never commit `corpus/`, `indexes/`, `models/`, `runs/` (all ignored); never put dev-set answers into `src/` or the image.
