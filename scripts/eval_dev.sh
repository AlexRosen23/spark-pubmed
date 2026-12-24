#!/usr/bin/env bash
# Runs inside the app image (see scripts/docker_task.sh). Scores Task 1 on the official samples and
# the landmark dev set, and Task 2 on the official samples. Outputs go to /work/runs/eval-<tag>/.
#   SPARK_DEV_SRC=1 SPARK_ENTRYPOINT=bash scripts/docker_task.sh /work/scripts/eval_dev.sh <tag> [t1|t2|all]
# Re-rank with cached LLM hints only (no LLM): HINTS=/work/runs/eval-v1/hints.jsonl T1_ARGS=--no-llm
set -u
TAG=${1:-dev}; WHAT=${2:-all}
O=/work/runs/eval-$TAG; mkdir -p "$O"
cd /work
export SPARK_LLM_LOG=$O/llama-server.log
py() { /opt/venv/bin/python -m "$@"; }
if [ "$WHAT" != t2 ]; then
  for set in ${T1_SETS:-samples/task1_sample dev/task1_landmarks}; do
    n=$(basename "$set")
    s=$(date +%s)
    py spark.task1 --questions "data/$set.jsonl" --out "$O/$n.run.jsonl" --debug "$O/$n.debug.jsonl" \
      --hints-cache "${HINTS:-$O/hints.jsonl}" ${T1_ARGS:-} 2> "$O/$n.err"
    echo "== $n ($(( $(date +%s) - s ))s)"
    py spark.evaluate t1 --run "$O/$n.run.jsonl" --gold "data/$set.jsonl" | tail -3
  done
fi
if [ "$WHAT" != t1 ]; then
  s=$(date +%s)
  py spark.task2 --questions data/samples/task2_sample_gold.jsonl --out "$O/task2.run.jsonl" 2> "$O/task2.err"
  echo "== task2 ($(( $(date +%s) - s ))s)"
  py spark.evaluate t2 --run "$O/task2.run.jsonl" --gold data/samples/task2_sample_gold.jsonl | tail -6
fi
