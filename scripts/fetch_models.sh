#!/bin/bash
# Fetch the open-weight models the system uses into ./models (run once, needs network).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY - <<'PYEOF'
from huggingface_hub import snapshot_download, hf_hub_download
for rid in ["ncbi/MedCPT-Cross-Encoder", "ncbi/MedCPT-Query-Encoder", "ncbi/MedCPT-Article-Encoder"]:
    p = snapshot_download(rid, local_dir=f"models/{rid.split('/')[1]}", allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin"] )
    print(p)
print(hf_hub_download("ggml-org/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", local_dir="models/llm"))
PYEOF
