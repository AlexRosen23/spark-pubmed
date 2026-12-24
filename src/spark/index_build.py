"""Build the BM25 index (tantivy), the doc lookup table and the citation-count array.

  python -m spark.index_build bm25     --corpus corpus/pubmed --index indexes/bm25   # resumable
  python -m spark.index_build finalize --corpus corpus/pubmed --index indexes/bm25   # lookup.npz + cites.npy

The index stores only pmid/year; titles and abstracts are read back from the framed corpus shards
(spark.docstore), which keeps the index ~3x smaller than a tantivy doc store.
Per shard the builder writes two sidecars into <index>/side/: <shard>.lk.npy (pmid, frame) and
<shard>.refs.npy (cited pmid, count). A shard is listed in the manifest only after its commit.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import tantivy

from .corpus import iter_frames, shard_paths

MANIFEST = "manifest.json"


def schema() -> tantivy.Schema:
    sb = tantivy.SchemaBuilder()
    sb.add_integer_field("pmid", stored=True, indexed=True, fast=True)
    sb.add_text_field("title", stored=False, tokenizer_name="en_stem", index_option="freq")
    sb.add_text_field("abstract", stored=False, tokenizer_name="en_stem", index_option="freq")
    sb.add_text_field("mesh", stored=False, tokenizer_name="en_stem", index_option="freq")
    sb.add_text_field("authors", stored=False, tokenizer_name="default", index_option="freq")
    sb.add_text_field("journal", stored=False, tokenizer_name="default", index_option="freq")
    sb.add_text_field("pubtypes", stored=False, tokenizer_name="default", index_option="basic")
    sb.add_integer_field("year", stored=True, indexed=True, fast=True)
    return sb.build()


MAX_PMID = 50_000_000  # cites.npy size; real PMIDs are < 4.3e7 (Dec 2026)


def _pmid(x) -> int:
    """A cited PMID as int, or 0 for malformed ReferenceList ids (one shard has 2635393000000000)."""
    try:
        v = int(x)
    except (TypeError, ValueError):
        return 0
    return v if 0 < v < MAX_PMID else 0


def to_doc(r: dict) -> tantivy.Document:
    return tantivy.Document(
        pmid=int(r["pmid"]),
        title=r.get("title") or "",
        abstract=r.get("abstract") or "",
        mesh=" ; ".join((r.get("mesh") or []) + (r.get("keywords") or [])),
        authors=", ".join(r.get("authors") or []),
        journal=r.get("journal") or "",
        pubtypes="; ".join(r.get("pubtypes") or []),
        year=int(r.get("year") or 0),
    )


def build_bm25(corpus: str, index_dir: str, heap_gb: float, threads: int, commit_every: int, limit: int = 0) -> None:
    side = os.path.join(index_dir, "side")
    os.makedirs(side, exist_ok=True)
    man_path = os.path.join(index_dir, MANIFEST)
    done: list[str] = json.load(open(man_path)) if os.path.exists(man_path) else []
    idx = tantivy.Index(schema(), path=index_dir, reuse=True)
    w = idx.writer(int(heap_gb * 1e9), threads)
    pending: list[str] = []
    t0 = time.time()
    n = 0
    dset = set(done)
    shards = [p for p in shard_paths(corpus) if os.path.basename(p) not in dset
              and os.path.exists(p.replace(".jsonl.zst", ".frames.npy"))]
    if limit:
        shards = shards[:limit]
    print(f"{len(done)} shards already indexed, {len(shards)} to go", flush=True)
    for i, p in enumerate(shards, 1):
        base = os.path.basename(p)
        lk: list[tuple[int, int]] = []
        refs: Counter = Counter()
        for fno, recs in iter_frames(p):
            for r in recs:
                pm = int(r["pmid"])
                lk.append((pm, fno))
                refs.update({v for v in (_pmid(x) for x in (r.get("refs") or [])) if v})
                if r.get("title") or r.get("abstract"):
                    w.add_document(to_doc(r))
                    n += 1
        np.save(os.path.join(side, base + ".lk.npy"), np.asarray(lk, dtype=np.int32).reshape(-1, 2))
        np.save(os.path.join(side, base + ".refs.npy"), np.asarray(sorted(refs.items()), dtype=np.int32).reshape(-1, 2))
        pending.append(base)
        if len(pending) >= commit_every or i == len(shards):
            w.commit()
            done += pending
            pending = []
            json.dump(done, open(man_path + ".tmp", "w"))
            os.replace(man_path + ".tmp", man_path)
            el = time.time() - t0
            print(f"committed {len(done)} shards, {n} docs this run, {n / max(el, 1e-9):.0f} docs/s", flush=True)
    w.wait_merging_threads()


def finalize(corpus: str, index_dir: str) -> None:
    """Merge sidecars into lookup.npz (pmid -> shard, frame) and cites.npy (pmid -> in-corpus citations)."""
    side = os.path.join(index_dir, "side")
    shards = [os.path.basename(p) for p in shard_paths(corpus)]
    done = set(json.load(open(os.path.join(index_dir, MANIFEST))))
    shards = [s for s in shards if s in done]
    pm, sh, fr = [], [], []
    cites = np.zeros(50_000_000, dtype=np.int32)
    for si, s in enumerate(shards):
        lk = np.load(os.path.join(side, s + ".lk.npy"))
        pm.append(lk[:, 0]); fr.append(lk[:, 1]); sh.append(np.full(len(lk), si, dtype=np.int16))
        rf = np.load(os.path.join(side, s + ".refs.npy"))
        if len(rf):
            ok = rf[:, 0] < cites.size
            np.add.at(cites, rf[ok, 0], rf[ok, 1])
    pm = np.concatenate(pm); sh = np.concatenate(sh); fr = np.concatenate(fr)
    # later shards win for duplicate pmids (newer record versions)
    order = np.lexsort((np.arange(len(pm)), pm))
    pm, sh, fr = pm[order], sh[order], fr[order]
    last = np.r_[pm[1:] != pm[:-1], True]
    pm, sh, fr = pm[last], sh[last], fr[last]
    np.savez(os.path.join(index_dir, "lookup.npz"), pmid=pm, shard=sh, frame=fr, shards=np.asarray(shards))
    np.save(os.path.join(index_dir, "cites.npy"), cites)
    print(f"lookup: {len(pm)} pmids over {len(shards)} shards; cites: {int((cites > 0).sum())} cited, max {int(cites.max())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["bm25", "finalize"])
    ap.add_argument("--corpus", default="corpus/pubmed")
    ap.add_argument("--index", default="indexes/bm25")
    ap.add_argument("--heap-gb", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--commit-every", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0, help="index at most N new shards this run")
    a = ap.parse_args()
    if a.what == "bm25":
        build_bm25(a.corpus, a.index, a.heap_gb, a.threads, a.commit_every, a.limit)
    else:
        finalize(a.corpus, a.index)


if __name__ == "__main__":
    main()
