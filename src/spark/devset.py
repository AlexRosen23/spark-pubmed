"""Build local dev sets (never shipped in the image, never used at inference).

  python -m spark.devset resolve --inp data/dev/task1_landmarks_unresolved.jsonl --out data/dev/task1_landmarks.jsonl
      resolve hand-written (question, known title, year) to PMIDs by exact-ish title lookup in the index
  python -m spark.devset sample-t1 --out data/dev/task1_synth_seed.jsonl --n 150
      pick well-cited original papers as seeds for LLM-written known-item questions
"""
from __future__ import annotations

import argparse
import json
import random
import re

from .search import Corpus
from .task1 import title_match


def resolve(c: Corpus, inp: str, out: str) -> None:
    ok = miss = 0
    with open(out, "w") as fo:
        for line in open(inp):
            r = json.loads(line)
            hits = c.bm25(r["title"], 20, fields=["title"])
            best = None
            for d in hits:
                tm = title_match(r["title"], d.title)
                if tm >= 0.85 and (not r.get("year") or abs(d.year - int(r["year"])) <= 1):
                    if best is None or tm > best[0]:
                        best = (tm, d)
            if best:
                ok += 1
                fo.write(json.dumps({"q": r["q"], "gold": [str(best[1].pmid)], "title": best[1].title, "year": best[1].year}) + "\n")
            else:
                miss += 1
                print(f"MISS: {r['title'][:80]} (top: {[ (d.pmid, d.title[:50], d.year) for d in hits[:2]]})")
    print(f"resolved {ok}, missed {miss}")


def sample_t1(c: Corpus, out: str, n: int, seed: int = 11) -> None:
    import numpy as np

    rng = random.Random(seed)
    cites = np.asarray(c.cites) if c.cites is not None else None
    picks = []
    if cites is not None:
        for lo, hi, k in ((500, 10**9, n // 4), (100, 500, n // 4), (20, 100, n // 4), (0, 20, n - 3 * (n // 4))):
            ids = np.nonzero((cites >= lo) & (cites < hi))[0]
            rng.shuffle(ids := list(ids))
            got = 0
            for pm in ids:
                d = c.get(int(pm))
                if not d or not d.abstract or len(d.abstract) < 400:
                    continue
                pts = " ".join(d.pubtypes).lower()
                if re.search(r"review|comment|editorial|letter|erratum|guideline", pts):
                    continue
                picks.append({"pmid": d.pmid, "title": d.title, "abstract": d.abstract[:1500], "year": d.year,
                              "journal": d.journal, "cites": int(cites[pm])})
                got += 1
                if got >= k:
                    break
    with open(out, "w") as fo:
        for p in picks:
            fo.write(json.dumps(p) + "\n")
    print(f"wrote {len(picks)} seeds")


WRITE_SYS = "You write evaluation questions for a biomedical literature search benchmark. Answer with JSON only."
WRITE_PROMPT = """Here is a PubMed record.
Title: {title}
Year: {year}; Journal: {journal}
Abstract: {abstract}

Write ONE natural-language request that a researcher might ask to find exactly this paper, in the style of:
- "Which paper first reported ...?"
- "What study showed that ... in ...?"
- "Which publication introduced ...?"
Describe the key finding or contribution in your own words. Do not copy the title or any 4+ word phrase from it.
Do not mention the journal or authors. Return JSON {{"q": "..."}}"""


def write_t1(inp: str, out: str) -> None:
    from .llm import LLM, parse_json

    llm = LLM()
    n = 0
    with open(out, "w") as fo:
        for line in open(inp):
            s = json.loads(line)
            r = parse_json(llm.chat(WRITE_SYS, WRITE_PROMPT.format(**s), max_tokens=120, temperature=0.3, json_mode=True)) or {}
            q = r.get("q") if isinstance(r, dict) else None
            if q:
                fo.write(json.dumps({"q": q, "gold": [str(s["pmid"])], "cites": s["cites"]}) + "\n")
                n += 1
    print(f"wrote {n} questions")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["resolve", "sample-t1", "write-t1"])
    ap.add_argument("--inp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--index", default="indexes/bm25")
    ap.add_argument("--corpus", default="corpus/pubmed")
    a = ap.parse_args()
    if a.what == "write-t1":
        return write_t1(a.inp, a.out)
    c = Corpus(a.index, a.corpus)
    if a.what == "resolve":
        resolve(c, a.inp, a.out)
    else:
        sample_t1(c, a.out, a.n)


if __name__ == "__main__":
    main()
