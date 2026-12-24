#!/bin/bash
# Fetch the open-weight models the system uses into ./models (run once, needs network).
#   MedCPT Cross/Query/Article encoders (NCBI, public domain) and Qwen3.5-4B Q4_K_M GGUF (Apache-2.0).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY - <<'PYEOF'
from huggingface_hub import snapshot_download
for rid in ["ncbi/MedCPT-Cross-Encoder", "ncbi/MedCPT-Query-Encoder", "ncbi/MedCPT-Article-Encoder"]:
    print(snapshot_download(rid, local_dir=f"models/{rid.split('/')[1]}", allow_patterns=["*.json", "*.txt", "*.safetensors"] + (["*.bin"] if "Cross" in rid else [])))
PYEOF
mkdir -p models/llm
curl -L --fail --retry 5 -C - -o models/llm/Qwen3.5-4B-Q4_K_M.gguf \
  https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf
shasum -a 256 models/llm/*.gguf models/*/model.safetensors models/MedCPT-Cross-Encoder/pytorch_model.bin | tee models/SHA256SUMS
