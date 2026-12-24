"""Offline end-to-end self test: build a tiny index from the bundled sample shard, answer the bundled
questions for both tasks (with the LLM if present), and validate the output formats."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.environ.get("SPARK_SELFTEST", "/app/selftest")


def run() -> int:
    from .evaluate import check_t1_record, check_t2_record
    from .index_build import build_bm25, finalize
    from .search import Corpus
    from .task1 import Task1, submission_record as sub1
    from .task2 import Task2, submission_record as sub2

    corpus = os.path.join(HERE, "corpus")
    tmp = tempfile.mkdtemp(prefix="spark-selftest-")
    try:
        t0 = time.time()
        idx = os.path.join(tmp, "bm25")
        build_bm25(corpus, idx, heap_gb=0.2, threads=1, commit_every=50)
        finalize(corpus, idx)
        c = Corpus(idx, corpus)
        print(f"index: {c.num_docs} docs in {time.time() - t0:.1f}s")
        use_llm = os.environ.get("SPARK_SELFTEST_LLM", "1") == "1"
        try:
            t1 = Task1(c, use_llm=use_llm)
        except RuntimeError as e:
            print(f"LLM unavailable ({e}); running retrieval-only")
            t1, use_llm = Task1(c, use_llm=False), False
        fails = 0
        q1 = [json.loads(l) for l in open(os.path.join(HERE, "task1_questions.jsonl"))]
        for i, r in enumerate(q1, 1):
            q = r["metadata"]["info_need"]
            ranked = t1.rank(q)
            out = sub1(r, [p for p, _, _ in ranked[:5]], "selftest", "selftest", i)
            errs = check_t1_record(out)
            exp = r.get("expect")
            hit = exp is None or (f"PMID: {exp}" in out["response"])
            fails += bool(errs) + (not hit)
            print(f"task1 {'OK ' if not errs and hit else 'BAD'} {out['response'][:3]} expect={exp} errs={errs}")
        if t1.llm:
            t1.llm.close()
        t2 = Task2(c, use_llm=use_llm)
        q2 = [json.loads(l) for l in open(os.path.join(HERE, "task2_questions.jsonl"))]
        for i, r in enumerate(q2, 1):
            out = sub2(r, t2.answer(r["metadata"]["info_need"]), "selftest", "selftest", i)
            errs = check_t2_record(out)
            fails += bool(errs)
            print(f"task2 {'OK ' if not errs else 'BAD'} refs={len(out['references'])} errs={errs[:2]}")
            print("  " + out["response_str"].replace("\n", "\n  ")[:900])
        print(f"selftest {'PASSED' if not fails else 'FAILED'} in {time.time() - t0:.0f}s (llm={use_llm})")
        return 1 if fails else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run())
