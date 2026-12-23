"""Local evaluation + format checks.

  python -m spark.evaluate t1 --run run.jsonl --gold gold.jsonl
  python -m spark.evaluate t1-tune --debug dbg.jsonl --gold gold.jsonl     # re-weight cached features
  python -m spark.evaluate t2 --run run2.jsonl --gold gold2.jsonl [--index ... --corpus ...]

Gold formats (jsonl): Task 1 {"id"|"q", "gold": ["123", ...] or "Unanswerable"};
Task 2 {"id", "q", "gold": [pmids...]} (citation recall proxy for nugget recall).
"""
from __future__ import annotations

import argparse
import json
import re
import sys

ID_RE = re.compile(r"^(PMID: \d+|PMCID: PMC\d+)$")


def _gold_map(path: str) -> dict[str, object]:
    g = {}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if "metadata" in r:  # a sample-submission file used as gold
            md = r["metadata"]
            key = md.get("info_need") or md.get("request")
            ans = [x.split(":")[-1].strip() for x in r.get("response", [])] or "Unanswerable"
        else:
            key, ans = r.get("q"), r.get("gold")
        g[key] = ans
    return g


def _qtext(r: dict) -> str:
    md = r.get("metadata", {})
    return md.get("info_need") or md.get("request") or r.get("q", "")


def check_t1_record(r: dict) -> list[str]:
    errs = []
    md = r.get("metadata")
    if not isinstance(md, dict):
        return ["missing metadata"]
    for k in ("team_id", "submission_id", "info_need_id", "info_need"):
        if not isinstance(md.get(k), str) or not md.get(k):
            errs.append(f"metadata.{k} missing")
    resp = r.get("response")
    if not isinstance(resp, list) or len(resp) > 5:
        errs.append("response must be a list of <=5 ids")
    else:
        errs += [f"bad id {x!r}" for x in resp if not (isinstance(x, str) and ID_RE.match(x))]
    return errs


def rr(pred: list[str], gold) -> float:
    if gold == "Unanswerable":
        return 1.0 if not pred else 0.0
    gs = {str(x).replace("PMID:", "").strip() for x in gold}
    for i, p in enumerate(pred, 1):
        if p in gs:
            return 1.0 / i
    return 0.0


def eval_t1(run: str, gold: str) -> float:
    g = _gold_map(gold)
    rows, errs = [], 0
    for line in open(run):
        r = json.loads(line)
        e = check_t1_record(r)
        if e:
            errs += 1
            print("FORMAT", e, file=sys.stderr)
        q = _qtext(r)
        if q not in g:
            continue
        pred = [x.split(":")[-1].strip() for x in r.get("response", [])]
        rows.append((q, rr(pred, g[q]), pred[:3], g[q]))
    for q, s, p, gg in rows:
        print(f"RR={s:.2f} pred={p} gold={gg} | {q[:80]}")
    mrr = sum(s for _, s, _, _ in rows) / max(1, len(rows))
    print(f"\nTask1 MRR@5 = {mrr:.4f} over {len(rows)} questions; format errors: {errs}")
    return mrr


def tune_t1(debug: str, gold: str, rounds: int = 3) -> dict:
    from .task1 import DEFAULT_W

    g = _gold_map(gold)
    data = []
    for line in open(debug):
        r = json.loads(line)
        if r["q"] in g:
            data.append(([(str(p), f) for p, _, f in r["ranked"]], g[r["q"]]))

    def mrr(w):
        tot = 0.0
        for cands, gold_ in data:
            ranked = sorted(cands, key=lambda x: -sum(w[k] * v for k, v in x[1].items()))
            tot += rr([p for p, _ in ranked[:5]], gold_)
        return tot / max(1, len(data))

    w = dict(DEFAULT_W)
    best = mrr(w)
    print(f"start MRR {best:.4f} on {len(data)}")
    grid = [0, 0.25, 0.5, 1, 2, 4]
    for _ in range(rounds):
        for k in list(w):
            base = w[k]
            for m in grid:
                w[k] = base * m if base else m
                s = mrr(w)
                if s > best + 1e-9:
                    best, base = s, w[k]
            w[k] = base
        print(f"round MRR {best:.4f} {w}")
    return w


def _ids(record_id: str) -> tuple[str, str]:
    pm = re.search(r"PMID:\s*(\d+)", record_id or "")
    pc = re.search(r"(PMC\d+)", record_id or "")
    return (pm.group(1) if pm else "", pc.group(1) if pc else "")


def check_t2_record(r: dict) -> list[str]:
    errs = []
    md = r.get("metadata")
    if not isinstance(md, dict):
        return ["missing metadata"]
    for k in ("team_id", "submission_id", "info_need_id", "info_need"):
        if not md.get(k):
            errs.append(f"metadata.{k} missing")
    if not isinstance(r.get("response_str"), str):
        errs.append("response_str missing")
    if r.get("response_str") == "Unanswerable":
        return errs
    refs = r.get("references")
    if not isinstance(refs, list):
        errs.append("references must be a list")
        refs = []
    ref_ids = set()
    for x in refs:
        if not all(k in x for k in ("reference_id", "ref_excerpt", "record_id")):
            errs.append(f"reference missing keys: {x}")
        ref_ids.add(str(x.get("reference_id")))
        if not any(_ids(x.get("record_id", ""))):
            errs.append(f"bad record_id {x.get('record_id')!r}")
    sents = r.get("sentences")
    if not isinstance(sents, list):
        errs.append("sentences must be a list")
        sents = []
    for i, s in enumerate(sents, 1):
        if not (isinstance(s, dict) and len(s) == 1):
            errs.append(f"sentence {i} must be a single-key object")
            continue
        (k, v), = s.items()
        if k != f"sentence{i}":
            errs.append(f"sentence key {k} != sentence{i}")
        for c in v.get("supported_citations", []):
            if str(c) not in ref_ids:
                errs.append(f"sentence{i} cites unknown reference {c}")
    for m in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", r.get("response_str", "").split("\nReferences")[0]):
        for c in re.split(r"\s*,\s*", m):
            if c not in ref_ids:
                errs.append(f"inline [{c}] has no reference")
    return errs


def eval_t2(run: str, gold: str | None, index: str | None, corpus: str | None) -> None:
    g = _gold_map(gold) if gold else {}
    store = None
    if index and corpus:
        from .search import Corpus

        store = Corpus(index, corpus)
    n = fmt = 0
    rec_sum = prec_sum = n_gold = 0.0
    verb_ok = verb_tot = 0
    words = []
    for line in open(run):
        r = json.loads(line)
        n += 1
        e = check_t2_record(r)
        if e:
            fmt += 1
            print("FORMAT", r.get("metadata", {}).get("info_need_id"), e[:3], file=sys.stderr)
        body = r.get("response_str", "").split("\nReferences")[0]
        words.append(len(body.split()))
        cited = {(_ids(x["record_id"])[0]) for x in r.get("references", [])}
        q = _qtext(r)
        if q in g and isinstance(g[q], list):
            gs = set(g[q])
            hit = len(gs & cited)
            rec_sum += hit / len(gs)
            prec_sum += hit / max(1, len(cited))
            n_gold += 1
        if store:
            for x in r.get("references", []):
                pm, _ = _ids(x["record_id"])
                d = store.get(pm) if pm else None
                verb_tot += 1
                ex = re.sub(r"\s+", " ", x.get("ref_excerpt", "")).strip()
                if d and ex and ex in re.sub(r"\s+", " ", d.text):
                    verb_ok += 1
    print(f"Task2: {n} responses, format errors {fmt}, mean words {sum(words) / max(1, len(words)):.0f}")
    if n_gold:
        print(f"  gold-citation recall {rec_sum / n_gold:.3f}, citation precision {prec_sum / n_gold:.3f} over {int(n_gold)}")
    if verb_tot:
        print(f"  verbatim excerpts {verb_ok}/{verb_tot} ({verb_ok / verb_tot:.1%})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["t1", "t1-tune", "t2"])
    ap.add_argument("--run")
    ap.add_argument("--gold")
    ap.add_argument("--debug")
    ap.add_argument("--index")
    ap.add_argument("--corpus")
    a = ap.parse_args()
    if a.what == "t1":
        eval_t1(a.run, a.gold)
    elif a.what == "t1-tune":
        print(json.dumps(tune_t1(a.debug, a.gold)))
    else:
        eval_t2(a.run, a.gold, a.index, a.corpus)


if __name__ == "__main__":
    main()
