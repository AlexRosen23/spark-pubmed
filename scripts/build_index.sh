#!/bin/bash
# Follow the ingest: index new shards in batches through the machine-wide heavy slot until all are done,
# then write lookup.npz + cites.npy. Safe to re-run after a reboot.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
# Optional local wrappers (the author's machine shares CPU with other jobs); without them commands run directly.
CPU=${SPARK_CPU_WRAPPER:-$HOME/Development/notes/no-gpu/run-cpu-only.sh}; [ -x "$CPU" ] || CPU=
SLOT=${SPARK_SLOT_WRAPPER:-$HOME/Development/notes/heavy-slot.sh}
slot() { if [ -x "$SLOT" ]; then "$SLOT" "$@"; else shift 3; "$@"; fi; }  # slot run "<label>" -- cmd...
TOTAL=${TOTAL:-1306}
fails=0
sleep "${START_DELAY:-0}"
while :; do
  done_n=$(.venv/bin/python -c "import json,os;p='indexes/bm25/manifest.json';print(len(json.load(open(p))) if os.path.exists(p) else 0)")
  ready=$(ls corpus/pubmed/*.frames.npy 2>/dev/null | wc -l | tr -d ' ')
  echo "$(date '+%F %T') indexed=$done_n ready=$ready total=$TOTAL"
  if [ "$done_n" -ge "$TOTAL" ]; then break; fi
  if [ $((ready - done_n)) -ge 100 ] || { [ "$ready" -ge "$TOTAL" ] && [ "$ready" -gt "$done_n" ]; }; then
    if slot run "spark-pubmed: bm25 index batch" -- $CPU .venv/bin/python -m spark.index_build bm25 --limit 300 --threads 2 --heap-gb 1.5; then
      fails=0; sleep 180          # give queued jobs a turn at the heavy slot (master 12-23)
    else
      fails=$((fails + 1)); echo "$(date '+%F %T') batch failed ($fails)"
      [ "$fails" -ge 3 ] && { echo "giving up after 3 failed batches"; exit 1; }
      sleep 2700                  # back off 45 min after a failure instead of re-grabbing the slot
    fi
  else
    sleep 600
  fi
done
$CPU .venv/bin/python -m spark.index_build finalize
echo "$(date '+%F %T') index complete"
