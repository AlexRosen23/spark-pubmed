#!/bin/bash
# Follow the ingest: index new shards in batches through the machine-wide heavy slot until all are done,
# then write lookup.npz + cites.npy. Safe to re-run after a reboot.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
CPU=~/Development/notes/no-gpu/run-cpu-only.sh
SLOT=~/Development/notes/heavy-slot.sh
TOTAL=${TOTAL:-1306}
while :; do
  done_n=$(.venv/bin/python -c "import json,os;p='indexes/bm25/manifest.json';print(len(json.load(open(p))) if os.path.exists(p) else 0)")
  ready=$(ls corpus/pubmed/*.frames.npy 2>/dev/null | wc -l | tr -d ' ')
  echo "$(date '+%F %T') indexed=$done_n ready=$ready total=$TOTAL"
  if [ "$done_n" -ge "$TOTAL" ]; then break; fi
  if [ $((ready - done_n)) -ge 100 ] || { [ "$ready" -ge "$TOTAL" ] && [ "$ready" -gt "$done_n" ]; }; then
    $SLOT run "spark-pubmed: bm25 index batch" -- $CPU .venv/bin/python -m spark.index_build bm25 --limit 300 --threads 2 --heap-gb 1.5
  else
    sleep 600
  fi
done
$CPU .venv/bin/python -m spark.index_build finalize
echo "$(date '+%F %T') index complete"
