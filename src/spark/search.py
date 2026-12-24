"""BM25 search over the tantivy index, document lookup from framed shards, and corpus priors."""
from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import tantivy
import zstandard as zstd

from .index_build import schema

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']*")
# Words that describe the request rather than the paper; they only add noise to BM25.
META = set(
    """what which who whom whose when where why how was were is are be been being the a an of in on for to by with from
    and or that this these those it its as at into than then there their they them paper papers publication publications
    study studies article articles report reported reports reporting landmark seminal first original initial earliest
    describe described describes describing demonstrate demonstrated demonstrating show showed shown introduce introduced
    introducing discover discovered discovery identify identified find found finding findings result results resulted
    led lead leading cause caused publish published work research researchers scientists authors author journal
    did does do has have had can could would should may might also about any some known well new novel recent recently
    specific particular provided provides providing evidence give gives given name named title titled""".split()
)


# Context words that describe how a paper is known (prize, agency, guideline) rather than what it reports.
CONTEXT = set(
    """nobel prize award awarded american association society college fda approve approved approval accelerated
    pathway agency guideline guidelines recommendation recommendations change changed caused led lead leading
    resulted result concept mechanistic potential exploit demonstrated showed shown described describe introduced
    identified identify proposed version large fraction patients adults humans human""".split()
)


def clean_query(q: str, keep_meta: bool = False) -> str:
    toks = _TOKEN.findall(q)
    if not keep_meta:
        toks = [t for t in toks if t.lower() not in META]
    return " ".join(toks)


@dataclass
class Doc:
    pmid: int
    title: str = ""
    abstract: str = ""
    year: int = 0
    journal: str = ""
    pubtypes: list = field(default_factory=list)
    pmcid: str = ""
    authors: list = field(default_factory=list)
    mesh: list = field(default_factory=list)
    bm25: float = 0.0
    feats: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return f"{self.title} {self.abstract}".strip()

    @classmethod
    def from_rec(cls, r: dict) -> "Doc":
        return cls(pmid=int(r["pmid"]), title=r.get("title") or "", abstract=r.get("abstract") or "",
                   year=int(r.get("year") or 0), journal=r.get("journal") or "", pubtypes=r.get("pubtypes") or [],
                   pmcid=r.get("pmcid") or "", authors=r.get("authors") or [], mesh=r.get("mesh") or [])


class DocStore:
    """pmid -> record, read from the framed zstd shards with a small LRU of decoded frames."""

    def __init__(self, corpus_dir: str, lookup_path: str, cache_frames: int = 512):
        z = np.load(lookup_path)
        self.pmid, self.shard, self.frame = z["pmid"], z["shard"], z["frame"]
        self.paths = [os.path.join(corpus_dir, s) for s in z["shards"]]
        self.offs = [None] * len(self.paths)
        self.cache: OrderedDict = OrderedDict()
        self.cap = cache_frames
        self.dctx = zstd.ZstdDecompressor()

    def _frame(self, si: int, fi: int) -> dict:
        key = (si, fi)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        p = self.paths[si]
        if self.offs[si] is None:
            self.offs[si] = np.load(p.replace(".jsonl.zst", ".frames.npy"))
        offs = self.offs[si]
        end = int(offs[fi + 1]) if fi + 1 < len(offs) else os.path.getsize(p)
        with open(p, "rb") as fh:
            fh.seek(int(offs[fi]))
            raw = self.dctx.decompress(fh.read(end - int(offs[fi])))
        recs = {}
        for line in raw.decode("utf-8").split("\n"):
            if line.strip():
                r = json.loads(line)
                recs[int(r["pmid"])] = r
        self.cache[key] = recs
        if len(self.cache) > self.cap:
            self.cache.popitem(last=False)
        return recs

    def get(self, pmid: int) -> dict | None:
        i = int(np.searchsorted(self.pmid, pmid))
        if i >= len(self.pmid) or int(self.pmid[i]) != pmid:
            return None
        return self._frame(int(self.shard[i]), int(self.frame[i])).get(pmid)


def readable_index_dir(index_dir: str) -> str:
    """tantivy takes a lock file even to read. For a read-only index (a ro mount), read it through a
    temp folder of symlinks so the lock lands somewhere writable."""
    if os.access(index_dir, os.W_OK):
        return index_dir
    import tempfile

    tmp = tempfile.mkdtemp(prefix="spark-index-")
    for name in os.listdir(index_dir):
        if not name.startswith(".tantivy-"):
            os.symlink(os.path.join(os.path.abspath(index_dir), name), os.path.join(tmp, name))
    return tmp


class Corpus:
    def __init__(self, index_dir: str, corpus_dir: str):
        self.index = tantivy.Index(schema(), path=readable_index_dir(index_dir), reuse=True)
        self.index.reload()
        self.searcher = self.index.searcher()
        self.store = DocStore(corpus_dir, os.path.join(index_dir, "lookup.npz"))
        cp = os.path.join(index_dir, "cites.npy")
        self.cites = np.load(cp, mmap_mode="r") if os.path.exists(cp) else None

    @property
    def num_docs(self) -> int:
        return self.searcher.num_docs

    def doc_freq(self, term: str, fields=("title", "abstract", "mesh")) -> int:
        q = self.index.parse_query_lenient(term, list(fields))[0]
        return int(self.searcher.search(q, 1, count=True).count)

    def rare_terms(self, text: str, max_terms: int = 3) -> list[tuple[int, str]]:
        """Content terms of a request, rarest first (document frequency over title/abstract/mesh)."""
        terms = []
        for w in _TOKEN.findall(text.lower().replace("'s", "")):
            w = w.strip("-'")
            if len(w) > 2 and w.replace("-", "").isalnum() and w not in META and w not in CONTEXT and w not in terms:
                terms.append(w)
        dfs = sorted((self.doc_freq(t), t) for t in terms)
        return [x for x in dfs if x[0] > 0][: max(max_terms, 0) or None]

    def all_terms_by_cites(self, terms: list[str], k: int = 60, pool: int = 2000,
                           fields=("title", "abstract", "mesh")) -> list[int]:
        """Papers containing every term (stemmed), most-cited first."""
        if not terms:
            return []
        q = tantivy.Query.boolean_query(
            [(tantivy.Occur.Must, self.index.parse_query_lenient(t, list(fields))[0]) for t in terms])
        res = self.searcher.search(q, pool)
        pms = list(dict.fromkeys(int(self.searcher.doc(a).to_dict()["pmid"][0]) for _, a in res.hits))
        pms.sort(key=lambda p: -self.citations(p))
        return pms[:k]

    def citations(self, pmid: int) -> int:
        if self.cites is None or pmid >= len(self.cites):
            return 0
        return int(self.cites[pmid])

    def get(self, pmid: int | str) -> Doc | None:
        r = self.store.get(int(pmid))
        return Doc.from_rec(r) if r else None

    def bm25(self, text: str, k: int = 100, fields=None, boosts=None, year_range=None, hydrate: bool = True) -> list[Doc]:
        text = " ".join(_TOKEN.findall(text))
        if not text:
            return []
        fields = fields or ["title", "abstract", "mesh"]
        base = {"title": 2.0, "abstract": 1.0, "mesh": 0.6, "authors": 1.5, "journal": 0.5}
        base.update(boosts or {})
        q = self.index.parse_query_lenient(text, fields, field_boosts={f: base.get(f, 1.0) for f in fields})[0]
        if year_range:
            lo, hi = year_range
            yq = self.index.parse_query(f"year:[{int(lo)} TO {int(hi)}]", ["year"])
            q = tantivy.Query.boolean_query([(tantivy.Occur.Must, q), (tantivy.Occur.Must, yq)])
        res = self.searcher.search(q, k)
        out, seen = [], set()
        for score, addr in res.hits:
            pm = int(self.searcher.doc(addr).to_dict()["pmid"][0])
            if pm in seen:
                continue
            seen.add(pm)
            d = (self.get(pm) if hydrate else None) or Doc(pmid=pm)
            d.bm25 = float(score)
            out.append(d)
        return out
