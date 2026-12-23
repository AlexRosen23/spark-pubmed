"""Task 1: known-item & provenance retrieval.

Pipeline per question:
  1. optional LLM pass: guessed bibliographic records (title, first author, year, journal),
     a keyword query and a short hypothetical abstract (HyDE);
  2. several BM25 channels (cleaned question, keywords, each guessed title (+author), HyDE) fused by RRF;
  3. MedCPT cross-encoder on the fused head, plus bibliographic match and corpus priors
     (in-corpus citation count, publication type vs. question intent);
  4. linear score -> top 5 PMIDs.

  python -m spark.task1 --questions q.jsonl --out run.jsonl [--no-llm] [--team-id T --submission-id S]
"""
from __future__ import annotations

import argparse
import json
import os
import math
import re
import sys
import time
from difflib import SequenceMatcher

from .search import Corpus, Doc, clean_query

LANDMARK = re.compile(r"\b(landmark|seminal|first|original|discover\w*|introduc\w*|pioneer\w*|nobel|initial|earliest|founding)\b", re.I)
TRIAL = re.compile(r"\b(trial|randomi[sz]ed|phase (i|ii|iii|1|2|3)|fda|approv\w*)\b", re.I)
REVIEW_Q = re.compile(r"\b(review|meta-analys\w*|systematic|guideline|consensus|overview)\b", re.I)
SINCE = re.compile(r"\b(?:since|after)\s+((?:19|20)\d\d)\b", re.I)
BEFORE = re.compile(r"\bbefore\s+((?:19|20)\d\d)\b", re.I)

SYSTEM = (
    "You are an expert biomedical bibliographer with encyclopedic knowledge of PubMed. "
    "Given a request for one specific publication, identify the publication(s) most likely meant. "
    "Answer with JSON only."
)
PROMPT = """Request: {q}

Return JSON with these keys:
"candidates": up to 3 objects {{"title": exact or best-guess article title, "first_author": surname, "year": number, "journal": short name}}, most likely first;
"keywords": a short search query (6-12 words) of the key scientific terms, no question words;
"abstract": two sentences that the target paper's abstract would plausibly contain.
Write the JSON compactly on one line, with no indentation or line breaks."""


def question_text(rec: dict) -> str:
    md = rec.get("metadata", rec)
    return md.get("info_need") or md.get("request") or md.get("question") or rec.get("q") or ""


def rrf(lists: list[list[Doc]], k: float = 60.0, weights: list[float] | None = None) -> dict[int, float]:
    out: dict[int, float] = {}
    for li, docs in enumerate(lists):
        w = weights[li] if weights else 1.0
        for r, d in enumerate(docs):
            out[d.pmid] = out.get(d.pmid, 0.0) + w / (k + r + 1)
    return out


def _tok(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower())) - {"the", "of", "a", "an", "in", "and", "for", "on", "with", "to", "by"}


def title_match(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    ta, tb = _tok(a), _tok(b)
    jac = len(ta & tb) / max(1, len(ta | tb))
    return max(jac, SequenceMatcher(None, a.lower(), b.lower()).ratio() if abs(len(a) - len(b)) < 80 else 0.0)


DEFAULT_W = {
    "ce": 1.0,          # MedCPT cross-encoder logit
    "rrf": 60.0,        # fused BM25 evidence (rrf ~ 0.0-0.08)
    "guess": 6.0,       # best title match to an LLM-guessed record
    "author": 1.5,      # guessed first author appears among authors
    "year": 1.0,        # guessed year matches (+-1)
    "cites": 0.6,       # log1p(in-corpus citations), scaled by landmark intent
    "review_pen": 2.0,  # penalty for reviews when the request is for an original finding
    "notes_pen": 3.0,   # comments, errata, letters, news
    "trial": 1.0,       # trial publication type when the request is about a trial/approval
    "noabs_pen": 0.5,
    "early": 0.5,       # earliest among the strongest CE matches, for first/landmark requests
}


class Task1:
    def __init__(self, corpus: Corpus, use_llm: bool = True, ce_top: int = 60, weights: dict | None = None):
        from .rerank import CrossEncoder

        self.c = corpus
        self.ce = CrossEncoder()
        self.ce_top = ce_top
        self.w = dict(DEFAULT_W, **(weights or {}))
        self.llm = None
        if use_llm:
            from .llm import LLM

            self.llm = LLM()

    def llm_hints(self, q: str) -> dict:
        if not self.llm:
            return {}
        from .llm import parse_json

        try:
            out = parse_json(self.llm.chat(SYSTEM, PROMPT.format(q=q), max_tokens=400, json_mode=True)) or {}
            return out if isinstance(out, dict) else {}
        except Exception as e:  # noqa: BLE001
            print(f"llm error: {e}", file=sys.stderr)
            return {}

    def candidates(self, q: str, hints: dict) -> tuple[dict[int, Doc], dict[int, float], list[dict]]:
        yr = None
        m = SINCE.search(q)
        if m:
            yr = (int(m.group(1)), 2100)
        m = BEFORE.search(q)
        if m:
            yr = (1900, int(m.group(1)) - 1)
        lists, weights = [], []
        lists.append(self.c.bm25(clean_query(q), 200, year_range=yr)); weights.append(1.0)
        lists.append(self.c.bm25(clean_query(q), 100, fields=["title"], year_range=yr)); weights.append(0.5)
        kw = hints.get("keywords") if isinstance(hints.get("keywords"), str) else ""
        if kw:
            lists.append(self.c.bm25(kw, 150, year_range=yr)); weights.append(1.0)
        ab = hints.get("abstract") if isinstance(hints.get("abstract"), str) else ""
        if ab:
            lists.append(self.c.bm25(ab, 100, fields=["title", "abstract"], year_range=yr)); weights.append(0.7)
        guesses = [g for g in (hints.get("candidates") or []) if isinstance(g, dict) and g.get("title")]
        for gi, g in enumerate(guesses[:3]):
            text = str(g.get("title"))
            au = str(g.get("first_author") or "")
            lists.append(self.c.bm25(text, 30, fields=["title"], boosts={"title": 1.0})); weights.append(1.5 / (gi + 1))
            if au:
                lists.append(self.c.bm25(f"{text} {au}", 30, fields=["title", "authors"],
                                         boosts={"title": 1.0, "authors": 2.0})); weights.append(1.5 / (gi + 1))
        fused = rrf(lists, weights=weights)
        docs: dict[int, Doc] = {}
        for li in lists:
            for d in li:
                docs.setdefault(d.pmid, d)
        return docs, fused, guesses

    def rank(self, q: str, hints: dict | None = None, k: int | None = None) -> list[tuple[int, float, dict]]:
        hints = hints if hints is not None else self.llm_hints(q)
        docs, fused, guesses = self.candidates(q, hints)
        if not docs:
            return []
        head = sorted(fused, key=fused.get, reverse=True)[: max(self.ce_top, 10)]
        # always let guessed-title matches into the head
        for g in guesses:
            best = max(docs.values(), key=lambda d: title_match(str(g.get("title")), d.title))
            if best.pmid not in head:
                head.append(best.pmid)
        hd = [docs[p] for p in head]
        ce = self.ce.score(q, [d.text[:2000] for d in hd])
        landmark = bool(LANDMARK.search(q))
        trial_q = bool(TRIAL.search(q))
        review_q = bool(REVIEW_Q.search(q))
        w = self.w
        # priority signal: among the 10 best cross-encoder matches, earlier papers rank higher for "first" requests
        top10 = sorted(zip(hd, ce), key=lambda x: -x[1])[:10]
        years = sorted({d.year for d, _ in top10 if d.year})
        early_rank = {y: i for i, y in enumerate(years)}
        top10_ids = {d.pmid for d, _ in top10}
        scored = []
        for d, s in zip(hd, ce):
            pts = " ".join(d.pubtypes).lower()
            f = {"ce": float(s), "rrf": fused.get(d.pmid, 0.0)}
            gm = au = yr = 0.0
            for g in guesses:
                tm = title_match(str(g.get("title")), d.title)
                if tm > gm:
                    gm = tm
                    a = str(g.get("first_author") or "").lower()
                    au = 1.0 if a and any(a in x.lower() for x in d.authors) else 0.0
                    try:
                        yr = 1.0 if g.get("year") and abs(int(g["year"]) - d.year) <= 1 else 0.0
                    except (TypeError, ValueError):
                        yr = 0.0
            f["guess"], f["author"], f["year"] = gm, au, yr
            f["cites"] = math.log1p(self.c.citations(d.pmid)) * (1.0 if landmark else 0.4)
            is_review = "review" in pts or "meta-analysis" in pts
            f["review_pen"] = -1.0 if (is_review and not review_q) else 0.0
            f["notes_pen"] = -1.0 if re.search(r"comment|erratum|published erratum|letter|news|editorial|retraction", pts) else 0.0
            f["trial"] = 1.0 if (trial_q and "trial" in pts) else 0.0
            f["noabs_pen"] = -1.0 if not d.abstract else 0.0
            f["early"] = (1.0 - early_rank.get(d.year, 9) / max(1, len(years))) if (landmark and d.pmid in top10_ids) else 0.0
            score = sum(w[k_] * v for k_, v in f.items())
            scored.append((d.pmid, score, f))
        scored.sort(key=lambda x: -x[1])
        return scored[:k] if k else scored


def submission_record(rec: dict, pmids: list[int], team_id: str, sub_id: str, idx: int) -> dict:
    md = dict(rec.get("metadata") or {})
    md.setdefault("info_need_id", rec.get("id") or f"PMT1_{idx}")
    if "info_need" not in md:
        md["info_need"] = question_text(rec)
    md.pop("request", None)
    md["team_id"], md["submission_id"] = team_id, sub_id
    return {"metadata": {k: md[k] for k in ("team_id", "submission_id", "info_need_id", "info_need")},
            "response": [f"PMID: {p}" for p in pmids[:5]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default=os.environ.get("SPARK_INDEX", "indexes/bm25"))
    ap.add_argument("--corpus", default=os.environ.get("SPARK_CORPUS", "corpus/pubmed"))
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--hints-cache", default="", help="jsonl cache of LLM hints keyed by question")
    ap.add_argument("--team-id", default=os.environ.get("SPARK_TEAM_ID", "TEAM_ID"))
    ap.add_argument("--submission-id", default="run1")
    ap.add_argument("--debug", default="", help="write per-question features here")
    a = ap.parse_args()
    corpus = Corpus(a.index, a.corpus)
    t1 = Task1(corpus, use_llm=not a.no_llm)
    cache: dict[str, dict] = {}
    if a.hints_cache:
        try:
            for line in open(a.hints_cache):
                r = json.loads(line)
                cache[r["q"]] = r["hints"]
        except FileNotFoundError:
            pass
    recs = [json.loads(l) for l in open(a.questions) if l.strip()]
    dbg = open(a.debug, "w") if a.debug else None
    t0 = time.time()
    with open(a.out, "w") as fo:
        for i, rec in enumerate(recs, 1):
            q = question_text(rec)
            if q in cache:
                hints = cache[q]
            else:
                hints = t1.llm_hints(q)
                if a.hints_cache and t1.llm:
                    with open(a.hints_cache, "a") as fc:
                        fc.write(json.dumps({"q": q, "hints": hints}) + "\n")
                    cache[q] = hints
            ranked = t1.rank(q, hints)
            fo.write(json.dumps(submission_record(rec, [p for p, _, _ in ranked[:5]], a.team_id, a.submission_id, i)) + "\n")
            if dbg:
                dbg.write(json.dumps({"q": q, "hints": hints, "ranked": ranked}) + "\n")
            print(f"[{i}/{len(recs)}] {time.time() - t0:.0f}s {q[:70]} -> {[p for p, _, _ in ranked][:3]}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
