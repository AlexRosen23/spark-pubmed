# Contributing

- Branches: `feat/`, `fix/`, `chore/`, `docs/`; open a PR, never push to `main`.
- Unit tests (host, no torch): `PYTHONPATH=src ~/Development/notes/no-gpu/run-cpu-only.sh .venv/bin/python -m pytest -q tests`
- Anything that loads models runs in the container: `docker build -t spark-pubmed:dev . && docker run --rm --network none spark-pubmed:dev selftest`
- Heavy jobs (docker builds, index builds) go through `~/Development/notes/heavy-slot.sh run "<who: what>" -- <cmd>`.
- Never commit `corpus/`, `indexes/`, `models/`, `runs/` (all ignored); never put dev-set answers into `src/` or the image.
