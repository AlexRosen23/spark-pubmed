"""Local open-weight LLM through llama.cpp's llama-server (OpenAI-compatible HTTP on localhost).

If SPARK_LLM_URL is set, that server is used. Otherwise, when a GGUF model and a llama-server binary
are present, one is started as a subprocess on 127.0.0.1 (inside the container: no egress needed).
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request

DEFAULT_MODEL = os.environ.get("SPARK_LLM_MODEL", "models/llm/Qwen3.5-4B-Q4_K_M.gguf")


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class LLM:
    def __init__(self, url: str | None = None, model: str = DEFAULT_MODEL, ctx: int = 8192, threads: int | None = None):
        self.proc = None
        self.url = url or os.environ.get("SPARK_LLM_URL")
        if not self.url:
            binary = os.environ.get("SPARK_LLAMA_SERVER") or shutil.which("llama-server") or "/app/llama-server"
            if not (os.path.exists(model) and os.path.exists(binary)):
                raise RuntimeError(f"no LLM available (model={model}, server={binary})")
            port = _free_port()
            threads = threads or int(os.environ.get("SPARK_LLM_THREADS", str(max(2, (os.cpu_count() or 4) - 1))))
            cmd = [binary, "-m", model, "-c", str(ctx), "--host", "127.0.0.1", "--port", str(port),
                   "-t", str(threads), "-ngl", "0", "--jinja", "-np", "1", "--no-webui", "--reasoning", "off"]
            log = open(os.environ.get("SPARK_LLM_LOG", "/tmp/llama-server.log"), "w")
            env = dict(os.environ)  # the llama.cpp image ships its .so files next to the binary
            libdir = os.path.dirname(os.path.abspath(binary))
            env["LD_LIBRARY_PATH"] = libdir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            atexit.register(self.close)
            self.url = f"http://127.0.0.1:{port}"
        self._wait()

    def _wait(self, timeout: float = 600) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except Exception:  # noqa: BLE001
                pass
            if self.proc and self.proc.poll() is not None:
                log = os.environ.get("SPARK_LLM_LOG", "/tmp/llama-server.log")
                tail = open(log, errors="replace").read()[-1500:] if os.path.exists(log) else ""
                raise RuntimeError(f"llama-server exited during startup (code {self.proc.returncode}):\n{tail}")
            time.sleep(1)
        raise RuntimeError("llama-server did not become healthy")

    def chat(self, system: str, user: str, max_tokens: int = 256, temperature: float = 0.0, json_mode: bool = False) -> str:
        body = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": 7,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            out = json.loads(r.read())
        return out["choices"][0]["message"]["content"] or ""

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def parse_json(text: str):
    """Best-effort JSON extraction from a model reply."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1 :] if "\n" in text else text
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i : j + 1])
            except json.JSONDecodeError:
                continue
    return None
