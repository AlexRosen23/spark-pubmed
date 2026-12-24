#!/usr/bin/env bash
# Run a spark CLI subcommand in the app image, offline. OrbStack cannot read bind mounts under
# ~/Desktop (no macOS Files & Folders access), so the corpus, index and a work folder live in
# ~/Development/spark-pubmed-data (corpus/ and indexes/ here are symlinks to it). data/ and
# scripts/ are synced (and src/, used instead of the baked-in code when SPARK_DEV_SRC=1) into the work folder first; runs/ is synced back afterwards.
#   scripts/docker_task.sh task1 --questions /work/data/samples/task1_sample.jsonl --out /work/runs/t1.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
D="${SPARK_DATA:-$HOME/Development/spark-pubmed-data}"
IMAGE="${SPARK_IMAGE:-spark-pubmed:dev}"
mkdir -p "$D/work/runs"
rsync -a --delete data/ "$D/work/data/"
rsync -a --delete scripts/ "$D/work/scripts/"
rsync -a --delete --exclude __pycache__ src/ "$D/work/src/"
set +e
docker run --rm --network none \
  -e SPARK_LLM_THREADS="${SPARK_LLM_THREADS:-6}" \
  -e SPARK_TORCH_THREADS="${SPARK_TORCH_THREADS:-4}" \
  -e SPARK_TEAM_ID="${SPARK_TEAM_ID:-TEAM_ID}" \
  ${SPARK_DEV_SRC:+-e PYTHONPATH=/work/src} \
  ${HINTS:+-e HINTS="$HINTS"} ${T1_ARGS:+-e T1_ARGS="$T1_ARGS"} ${T1_SETS:+-e T1_SETS="$T1_SETS"} \
  -v "$D/indexes:/data/index:ro" \
  -v "$D/corpus:/data/corpus:ro" \
  -v "$D/work:/work" \
  ${SPARK_ENTRYPOINT:+--entrypoint "$SPARK_ENTRYPOINT"} \
  "$IMAGE" "$@"
rc=$?
rsync -a "$D/work/runs/" runs/
exit $rc
