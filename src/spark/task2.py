"""Task 2: open-ended exploratory questions -> concise, cited, evidence-grounded synthesis.

Pipeline per question:
  1. retrieve: BM25 (question + optional LLM keyword query) -> MedCPT cross-encoder over the head;
  2. evidence: split top abstracts into sentences, score each against the question with the
     cross-encoder, keep the best few per paper (verbatim excerpts, pronoun-led ones get the previous sentence);
  3. synthesize: a local LLM writes <=5 sentences that may only use numbered evidence, citing it
     (fallback: extractive answer from the top evidence when no LLM is available);
  4. check citations: every cited excerpt must lexically support its sentence; unsupported citations are
     dropped and sentences left without support are removed; references are renumbered by first use.

  python -m spark.task2 --questions q.jsonl --out run.jsonl [--no-llm]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from .search import Corpus, Doc, clean_query

SINCE = re.compile(r"\b(?:since|after)\s+((?:19|20)\d\d)\b", re.I)
_ABBR = r"(?<!\bet al)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bFig)(?<!\bNo)(?<!\bca)(?<!\bapprox)"
SENT_SPLIT = re.compile(_ABBR + r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
PRONOUN_START = re.compile(r"^(This|These|That|Those|It|They|Such|Its|Their|The latter|The former)\b")
CONFLICT = re.compile(r"\b(however|in contrast|conflicting|inconsistent|controvers\w*|no significant|did not|failed to|whereas|debate\w*|mixed|contradict\w*|unclear)\b", re.I)
STOP = set("the a an of in on for to by with from and or that this these those is are was were be been as at it its into than "
           "which who whom whose what when where how we our their there such may can could also not no".split())

SYSTEM = (
    "You are a biomedical research assistant writing for bench scientists. You write only what the numbered "
    "evidence excerpts state, citing them. You never use outside knowledge. Answer with JSON only."
)
PROMPT = """Question: {q}

Evidence excerpts (verbatim from PubMed abstracts):
{ev}

Write a concise answer of 2-5 sentences (50-100 words total) in plain prose that directly answers the question.
Rules:
- Every sentence must be supported by the excerpts it cites; cite 1-3 excerpt numbers per sentence.
- One principal fact per sentence; no background, no definitions, no advice, no markdown, no brackets.
- If excerpts disagree, say so explicitly and attribute each finding (for example "However, a trial found ...").
- Distinguish preclinical (animal / in vitro) from clinical evidence when relevant.
- If the excerpts do not answer the question at all, return {{"unanswerable": true}}.
Return JSON: {{"sentences": [{{"text": "...", "evidence": [1, 2]}}]}}"""

KW_SYSTEM = "You turn biomedical research questions into PubMed search queries. Answer with JSON only."
KW_PROMPT = """Question: {q}
Return JSON {{"query": "8-14 key biomedical terms and synonyms (gene/drug/disease names, abbreviations), no question words"}}"""


def question_text(rec: dict) -> str:
    md = rec.get("metadata", rec)
    return md.get("info_need") or md.get("request") or md.get("question") or rec.get("q") or ""


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    out = []
    for s in SENT_SPLIT.split(text):
        s = s.strip()
        # drop structured-abstract labels like "RESULTS:" at the start (keep the sentence itself verbatim otherwise)
        if len(s) >= 25:
            out.append(s)
    return out


def content(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9][a-z0-9\-]+", s.lower()) if t not in STOP and len(t) > 2}


def support(sentence: str, excerpt: str) -> float:
    a, b = content(sentence), content(excerpt)
    if not a:
        return 0.0
    return len(a & b) / len(a)


def short_cite(d: Doc) -> str:
    au = d.authors or []
    if len(au) > 3:
        names = ", ".join(au[:3]) + ", et al"
    else:
        names = ", ".join(au)
    parts = [p for p in (names, d.title.rstrip("."), d.journal, str(d.year) if d.year else "") if p]
    return ". ".join(parts) + f". PMID: {d.pmid}."


class Task2:
    def __init__(self, corpus: Corpus, use_llm: bool = True, n_docs: int = 12, per_doc: int = 2, n_ev: int = 12,
                 min_support: float = 0.35, unans_ce: float = -4.0, rec_w: float = 0.08, merge: str = "kw"):
        from .rerank import CrossEncoder

        self.c = corpus
        self.ce = CrossEncoder()
        self.n_docs, self.per_doc, self.n_ev = n_docs, per_doc, n_ev
        self.min_support, self.unans_ce = min_support, unans_ce
        # per-year recency bonus around 2018 (the curation SOP asks for "the most recent, highest-quality evidence")
        self.rec_w = rec_w
        # a paper both BM25 queries find is ranked by the keyword query's score ("kw", held-out 0.106 vs 0.077)
        # or by the question query's ("q", before 12-26)
        self.merge = merge
        self.llm = None
        if use_llm:
            from .llm import LLM

            self.llm = LLM()

    # ---------- retrieval ----------
    def keywords(self, q: str) -> str:
        if not self.llm:
            return ""
        from .llm import parse_json

        try:
            out = parse_json(self.llm.chat(KW_SYSTEM, KW_PROMPT.format(q=q), max_tokens=80, json_mode=True)) or {}
            return out.get("query", "") if isinstance(out, dict) else ""
        except Exception as e:  # noqa: BLE001
            print(f"llm kw error: {e}", file=sys.stderr)
            return ""

    def retrieve(self, q: str, kw: str = "") -> list[tuple[Doc, float]]:
        return self.rank(q, kw)[: self.n_docs]

    def rank(self, q: str, kw: str = "") -> list[tuple[Doc, float]]:
        """All cross-encoded candidates, best first (retrieve() keeps the top n_docs)."""
        m = SINCE.search(q)
        yr = (int(m.group(1)), 2100) if m else None
        pool: dict[int, Doc] = {}
        for text, k in ((clean_query(q), 150), (kw, 150)):
            if text:
                for d in self.c.bm25(text, k, year_range=yr):
                    if self.merge == "kw":
                        pool[d.pmid] = d
                    else:
                        pool.setdefault(d.pmid, d)
        docs = [d for d in pool.values() if d.abstract and "Retracted Publication" not in d.pubtypes]
        docs.sort(key=lambda d: -d.bm25)
        head = docs[:80]
        if not head:
            return []
        s = self.ce.score(q, [d.text[:2000] for d in head])
        want_review = bool(re.search(r"\b(review|meta-analys\w*|guideline|consensus)\b", q, re.I))
        adj = []
        for d, x in zip(head, s):
            pts = " ".join(d.pubtypes).lower()
            v = float(x)
            # guidelines: cite primary publications rather than reviews when available; prefer recent evidence
            if ("review" in pts) and not want_review and "systematic" not in pts and "meta-analysis" not in pts:
                v -= 0.7
            if re.search(r"comment|editorial|letter|erratum|news", pts):
                v -= 2.0
            v += self.rec_w * max(-8, min(8, (d.year or 2015) - 2018))
            adj.append((d, v))
        return sorted(adj, key=lambda x: -x[1])

    # ---------- evidence ----------
    def evidence(self, q: str, docs: list[tuple[Doc, float]]) -> list[dict]:
        cands = []
        for d, dscore in docs:
            sents = split_sentences(d.abstract)
            for i, s in enumerate(sents):
                ex = s
                if PRONOUN_START.match(s) and i > 0:
                    ex = sents[i - 1] + " " + s
                cands.append({"doc": d, "doc_score": float(dscore), "text": ex, "pos": i, "n": len(sents)})
        if not cands:
            return []
        ss = self.ce.score(q, [c["text"] for c in cands])
        for c, s in zip(cands, ss):
            # later sentences in an abstract carry results/conclusions
            c["score"] = float(s) + 0.3 * float(c["doc_score"]) + (0.5 if c["pos"] >= c["n"] / 2 else 0.0)
        cands.sort(key=lambda c: -c["score"])
        out, per = [], {}
        for c in cands:
            pm = c["doc"].pmid
            if per.get(pm, 0) >= self.per_doc:
                continue
            if any(support(c["text"], o["text"]) > 0.8 for o in out):
                continue
            per[pm] = per.get(pm, 0) + 1
            out.append(c)
            if len(out) >= self.n_ev:
                break
        return out

    # ---------- synthesis ----------
    def synthesize(self, q: str, ev: list[dict]) -> list[dict] | None:
        if self.llm:
            from .llm import parse_json

            lines = []
            for i, e in enumerate(ev, 1):
                d = e["doc"]
                pt = ", ".join(p for p in d.pubtypes if p != "Journal Article")[:60]
                lines.append(f"[{i}] ({d.year}{'; ' + pt if pt else ''}) {e['text']}")
            try:
                raw = self.llm.chat(SYSTEM, PROMPT.format(q=q, ev="\n".join(lines)), max_tokens=500, json_mode=True)
                out = parse_json(raw) or {}
                if isinstance(out, dict) and out.get("unanswerable"):
                    return None
                sents = out.get("sentences") if isinstance(out, dict) else None
                if isinstance(sents, list) and sents:
                    return [{"text": str(s.get("text", "")).strip(), "evidence": [int(x) for x in s.get("evidence", []) if str(x).isdigit()]}
                            for s in sents if isinstance(s, dict) and s.get("text")]
            except Exception as e:  # noqa: BLE001
                print(f"llm synth error: {e}", file=sys.stderr)
        # extractive fallback: top evidence from distinct papers, verbatim
        seen, out = set(), []
        for i, e in enumerate(ev, 1):
            if e["doc"].pmid in seen:
                continue
            seen.add(e["doc"].pmid)
            out.append({"text": e["text"], "evidence": [i]})
            if len(out) >= 4:
                break
        return out

    def check(self, sents: list[dict], ev: list[dict]) -> list[dict]:
        kept = []
        for s in sents:
            text = re.sub(r"\s*\[[^\]]*\]", "", s["text"]).strip()  # brackets are reserved for citations
            if not text:
                continue
            good = [i for i in s["evidence"] if 1 <= i <= len(ev) and support(text, ev[i - 1]["text"]) >= self.min_support]
            if not good:
                # try to rescue: best-supporting excerpt overall
                best = max(range(1, len(ev) + 1), key=lambda i: support(text, ev[i - 1]["text"]), default=None)
                if best and support(text, ev[best - 1]["text"]) >= self.min_support + 0.15:
                    good = [best]
            if good:
                kept.append({"text": text if text.endswith((".", "!", "?")) else text + ".", "evidence": good[:3]})
        return kept

    # ---------- output ----------
    def answer(self, q: str) -> dict:
        kw = self.keywords(q)
        docs = self.retrieve(q, kw)
        if not docs or docs[0][1] < self.unans_ce:
            return {"response_str": "Unanswerable", "sentences": [], "references": []}
        ev = self.evidence(q, docs)
        sents = self.synthesize(q, ev)
        if sents is None:
            return {"response_str": "Unanswerable", "sentences": [], "references": []}
        sents = self.check(sents, ev)
        if not sents:  # LLM output failed every check: fall back to extractive
            sents = self.check([{"text": e["text"], "evidence": [i]} for i, e in enumerate(ev[:3], 1)], ev)
        num: dict[int, int] = {}
        body, sent_objs = [], []
        for k, s in enumerate(sents, 1):
            ids = []
            for i in s["evidence"]:
                if i not in num:
                    num[i] = len(num) + 1
                ids.append(num[i])
            body.append(f"{s['text'][:-1]} [{', '.join(str(x) for x in ids)}]{s['text'][-1]}")
            sent_objs.append({f"sentence{k}": {"text": s["text"], "supported_citations": [str(x) for x in ids]}})
        refs, ref_lines = [], []
        for i, n in sorted(num.items(), key=lambda x: x[1]):
            d = ev[i - 1]["doc"]
            refs.append({"reference_id": str(n), "ref_excerpt": ev[i - 1]["text"], "record_id": f"PMID: {d.pmid}"})
            ref_lines.append(f"[{n}] {short_cite(d)}")
        resp = " ".join(body) + "\nReferences\n" + "\n".join(ref_lines)
        return {"response_str": resp, "sentences": sent_objs, "references": refs}


def submission_record(rec: dict, ans: dict, team_id: str, sub_id: str, idx: int) -> dict:
    md = dict(rec.get("metadata") or {})
    md.setdefault("info_need_id", rec.get("id") or f"PMT2_{idx}")
    md["info_need"] = md.get("info_need") or question_text(rec)
    md["team_id"], md["submission_id"] = team_id, sub_id
    out = {"metadata": {k: md[k] for k in ("team_id", "submission_id", "info_need_id", "info_need")}}
    out.update(ans)
    return out


def diag(t2: Task2, recs: list[dict], rec_ws: list[float], merges: tuple[str, ...] = ()) -> None:
    """Where the gold PMIDs land in retrieval, per pool merge, recency weight and question set ("set" field).
    Score = gold PMIDs in the top n_docs / min(n_docs, |gold|), averaged over questions. A record's "exclude"
    PMIDs (a held-out review itself) are removed first. Cross-encoder scores are computed once with no
    recency bonus; each rec_w is applied afterwards."""
    items = [(question_text(r), {str(x) for x in r.get("gold", [])}, {str(x) for x in r.get("exclude", [])},
              r.get("set", "dev")) for r in recs]
    kws = {q: t2.keywords(q) for q, *_ in items}
    for mg in merges or (t2.merge,):
        t2.rec_w, t2.merge = 0.0, mg
        raw = {q: [(d, v) for d, v in t2.rank(q, kws[q]) if str(d.pmid) not in ex] for q, _, ex, _ in items}
        for rw in rec_ws:
            per: dict[str, list[float]] = {}
            for q, g, _, st in items:
                ranked = sorted(raw[q], key=lambda x: -(x[1] + rw * max(-8, min(8, (x[0].year or 2015) - 2018))))
                top = {str(d.pmid) for d, _ in ranked[: t2.n_docs]}
                per.setdefault(st, []).append(len(g & top) / max(1, min(t2.n_docs, len(g))))
            line = "  ".join(f"{st}: {sum(v) / len(v):.3f} (n={len(v)})" for st, v in sorted(per.items()))
            print(f"DIAG rec_w={rw:.2f} merge={mg}  {line}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default=os.environ.get("SPARK_INDEX", "indexes/bm25"))
    ap.add_argument("--corpus", default=os.environ.get("SPARK_CORPUS", "corpus/pubmed"))
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--team-id", default=os.environ.get("SPARK_TEAM_ID", "TEAM_ID"))
    ap.add_argument("--submission-id", default="run1")
    ap.add_argument("--rec-w", type=float, default=float(os.environ.get("SPARK_T2_REC_W", "0.08")))
    ap.add_argument("--merge", choices=("q", "kw"), default=os.environ.get("SPARK_T2_MERGE", "kw"))
    ap.add_argument("--diag", help="retrieval check only: comma-separated recency weights, e.g. 0.08,0.15")
    ap.add_argument("--diag-merges", default="", help="pool merges for --diag, e.g. q,kw (default: --merge)")
    a = ap.parse_args()
    t2 = Task2(Corpus(a.index, a.corpus), use_llm=not a.no_llm, rec_w=a.rec_w, merge=a.merge)
    recs = [json.loads(l) for l in open(a.questions) if l.strip()]
    if a.diag:
        diag(t2, recs, [float(x) for x in a.diag.split(",")], tuple(m for m in a.diag_merges.split(",") if m))
        return
    t0 = time.time()
    with open(a.out, "w") as fo:
        for i, rec in enumerate(recs, 1):
            q = question_text(rec)
            ans = t2.answer(q)
            fo.write(json.dumps(submission_record(rec, ans, a.team_id, a.submission_id, i), ensure_ascii=False) + "\n")
            fo.flush()
            print(f"[{i}/{len(recs)}] {time.time() - t0:.0f}s {q[:60]} -> {len(ans['references'])} refs", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
