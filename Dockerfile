# SPARK PubMed/PMC challenge system: Task 1 (known-item retrieval) and Task 2 (grounded synthesis).
# CPU-only, fully offline at run time. llama.cpp's llama-server (from the official image) runs the local LLM.
FROM ghcr.io/ggml-org/llama.cpp:server AS base

USER root
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1
COPY requirements.txt /app/requirements.txt
RUN uv venv /opt/venv --python 3.12 \
 && uv pip install --python /opt/venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
 && uv pip install --python /opt/venv/bin/python -r /app/requirements.txt

FROM base AS app
# Open-weight models (bundled; no downloads at run time)
COPY models/MedCPT-Cross-Encoder /app/models/MedCPT-Cross-Encoder
COPY models/MedCPT-Query-Encoder /app/models/MedCPT-Query-Encoder
COPY models/MedCPT-Article-Encoder /app/models/MedCPT-Article-Encoder
COPY models/llm /app/models/llm
COPY selftest /app/selftest
COPY src /app/src

ARG TASK=task1
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    SPARK_MODELS=/app/models \
    SPARK_LLM_MODEL=/app/models/llm/Qwen3.5-4B-Q4_K_M.gguf \
    SPARK_LLAMA_SERVER=/app/llama-server \
    LD_LIBRARY_PATH=/app \
    SPARK_INDEX=/data/index/bm25 \
    SPARK_CORPUS=/data/corpus/pubmed \
    SPARK_TASK=${TASK} \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
WORKDIR /app
ENTRYPOINT ["python", "-m", "spark.cli"]
CMD ["--help"]
