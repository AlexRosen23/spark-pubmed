"""Time llama-server startup and one Task 1 hints call inside the image.

docker run --rm --network none -v "$PWD/scripts:/work/scripts:ro" --entrypoint /opt/venv/bin/python \
    spark-pubmed:dev /work/scripts/bench_llm.py
"""
import json
import os
import time
import urllib.request

from spark.llm import LLM
from spark.task1 import PROMPT, SYSTEM

Q = ("I'm looking for the case report on autoimmune cholangiopathy that mimicked hilar "
     "cholangiocarcinoma and was shown in VideoGIE.")

t0 = time.time()
llm = LLM()
print(f"startup {time.time() - t0:.1f}s threads={os.environ.get('SPARK_LLM_THREADS')}", flush=True)
for json_mode in (False, True):
    body = {
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(q=Q)}],
        "max_tokens": 400, "temperature": 0, "seed": 7,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    t = time.time()
    req = urllib.request.Request(llm.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        out = json.loads(r.read())
    tm = out.get("timings", {})
    print(f"json_mode={json_mode} wall {time.time() - t:.1f}s prompt_n={tm.get('prompt_n')} "
          f"prompt_tps={tm.get('prompt_per_second', 0):.1f} gen_n={tm.get('predicted_n')} "
          f"gen_tps={tm.get('predicted_per_second', 0):.1f}", flush=True)
    print(out["choices"][0]["message"]["content"][:600], flush=True)
llm.close()
