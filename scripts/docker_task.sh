#!/usr/bin/env bash
# Run a spark CLI subcommand in the app image, offline, with the local index,
# corpus, data and runs folders mounted. Usage:
#   scripts/docker_task.sh task1 --questions /work/data/samples/task1_sample.jsonl --out /work/runs/t1.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE="${SPARK_IMAGE:-spark-pubmed:dev}"
exec docker run --rm --network none \
  -e SPARK_LLM_THREADS="${SPARK_LLM_THREADS:-6}" \
  -e SPARK_TORCH_THREADS="${SPARK_TORCH_THREADS:-4}" \
  -e SPARK_TEAM_ID="${SPARK_TEAM_ID:-TEAM_ID}" \
  -v "$PWD/indexes:/data/index:ro" \
  -v "$PWD/corpus:/data/corpus:ro" \
  -v "$PWD/data:/work/data" \
  -v "$PWD/runs:/work/runs" \
  "$IMAGE" "$@"
