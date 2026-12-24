"""Stream the SPARK PubMed baseline (NCBI FTP .pubmed-spark) into compact zstd JSONL shards.

One output shard per baseline file: corpus/pubmed/pubmed27nXXXX.jsonl.zst
Each line: {"pmid","title","abstract","year","journal","pubtypes","mesh","keywords","pmcid","doi","authors","refs"}

Resumable: a shard is written to *.tmp and renamed only when complete, and existing shards are skipped.
The .xml.gz is downloaded to a temp file, md5-checked, parsed, then deleted (no 22 GB kept on disk).

Usage:
  python -m spark.ingest --out corpus/pubmed --workers 2            # whole baseline
  python -m spark.ingest --out corpus/pubmed --files 1-3            # a few files (testing)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed

import zstandard as zstd

BASE = "https://ftp.ncbi.nlm.nih.gov/pubmed/.pubmed-spark/"
UA = {"User-Agent": "spark-pubmed-ingest/0.1"}


def list_files() -> list[str]:
    html = urllib.request.urlopen(urllib.request.Request(BASE, headers=UA), timeout=60).read().decode()
    return sorted(set(re.findall(r'(pubmed\d+n\d{4}\.xml\.gz)"', html)))


def _text(el) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def _year(article) -> int | None:
    for path in ("Journal/JournalIssue/PubDate/Year", "ArticleDate/Year"):
        y = article.find(path)
        if y is not None and y.text and y.text[:4].isdigit():
            return int(y.text[:4])
    md = article.find("Journal/JournalIssue/PubDate/MedlineDate")
    if md is not None and md.text:
        m = re.search(r"(1[89]\d\d|20\d\d)", md.text)
        if m:
            return int(m.group(1))
    return None


def parse_article(pa) -> dict | None:
    mc = pa.find("MedlineCitation")
    if mc is None:
        return None
    pmid = _text(mc.find("PMID"))
    art = mc.find("Article")
    if not pmid or art is None:
        return None
    title = _text(art.find("ArticleTitle")) or _text(art.find("VernacularTitle"))
    parts = []
    for at in art.findall("Abstract/AbstractText"):
        t = _text(at)
        if not t:
            continue
        lab = at.get("Label")
        parts.append(f"{lab}: {t}" if lab and lab.upper() not in ("UNLABELLED", "UNASSIGNED") else t)
    abstract = " ".join(parts)
    authors = []
    for au in art.findall("AuthorList/Author"):
        ln = _text(au.find("LastName"))
        ini = _text(au.find("Initials"))
        if ln:
            authors.append(f"{ln} {ini}".strip())
        else:
            cn = _text(au.find("CollectiveName"))
            if cn:
                authors.append(cn)
    if len(authors) > 6:
        authors = authors[:5] + [authors[-1]]
    pubtypes = [_text(p) for p in art.findall("PublicationTypeList/PublicationType")]
    mesh = [_text(d) for d in mc.findall("MeshHeadingList/MeshHeading/DescriptorName")]
    chems = [_text(c) for c in mc.findall("ChemicalList/Chemical/NameOfSubstance")]
    kws = [_text(k) for k in mc.findall("KeywordList/Keyword")]
    pmcid = doi = ""
    pd = pa.find("PubmedData")
    refs: list[str] = []
    if pd is not None:
        for aid in pd.findall("ArticleIdList/ArticleId"):
            t = (aid.get("IdType") or "").lower()
            if t == "pmc":
                pmcid = (aid.text or "").strip()
            elif t == "doi":
                doi = (aid.text or "").strip()
        for ref in pd.findall("ReferenceList/Reference/ArticleIdList/ArticleId"):
            if (ref.get("IdType") or "").lower() == "pubmed" and ref.text and ref.text.strip().isdigit():
                refs.append(ref.text.strip())
    return {
        "pmid": pmid,
        "title": title,
        "abstract": abstract,
        "year": _year(art),
        "journal": _text(art.find("Journal/ISOAbbreviation")) or _text(art.find("Journal/Title")),
        "pubtypes": pubtypes,
        "mesh": mesh + chems,
        "keywords": kws,
        "pmcid": pmcid,
        "doi": doi,
        "authors": authors,
        "refs": refs,
    }


def parse_stream(fh):
    for _, el in ET.iterparse(fh, events=("end",)):
        if el.tag == "PubmedArticle":
            rec = parse_article(el)
            el.clear()
            if rec:
                yield rec
        elif el.tag == "DeleteCitation":
            el.clear()


def _download(name: str, dest: str) -> None:
    md5_expected = urllib.request.urlopen(urllib.request.Request(BASE + name + ".md5", headers=UA), timeout=60).read().decode()
    md5_expected = md5_expected.strip().split()[-1]
    for attempt in range(5):
        try:
            h = hashlib.md5()
            with urllib.request.urlopen(urllib.request.Request(BASE + name, headers=UA), timeout=300) as r, open(dest, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    h.update(b)
                    f.write(b)
            if h.hexdigest() == md5_expected:
                return
            raise IOError(f"md5 mismatch for {name}")
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
            print(f"retry {name}: {e}", file=sys.stderr)


FRAME = 256  # records per independent zstd frame (random access unit)


def write_framed(records, out: str) -> tuple[int, int]:
    """Write records as concatenated independent zstd frames + a .frames.npy of frame byte offsets.

    The shard is then both a sequential corpus file and a random-access doc store."""
    import numpy as np

    cctx = zstd.ZstdCompressor(level=9)
    offsets: list[int] = []
    n = with_abs = 0
    buf: list[bytes] = []
    with open(out + ".tmp", "wb") as fo:
        def flush():
            if buf:
                offsets.append(fo.tell())
                fo.write(cctx.compress(b"".join(buf)))
                buf.clear()
        for rec in records:
            buf.append((json.dumps(rec, ensure_ascii=False) + "\n").encode())
            n += 1
            with_abs += bool(rec.get("abstract"))
            if len(buf) >= FRAME:
                flush()
        flush()
    np.save(out + ".frames.tmp.npy", np.asarray(offsets, dtype=np.int64))
    os.replace(out + ".frames.tmp.npy", out.replace(".jsonl.zst", ".frames.npy"))
    os.replace(out + ".tmp", out)
    return n, with_abs


def process_file(name: str, out_dir: str) -> tuple[str, int, int]:
    out = os.path.join(out_dir, name.replace(".xml.gz", ".jsonl.zst"))
    if os.path.exists(out) and os.path.exists(out.replace(".jsonl.zst", ".frames.npy")):
        return name, -1, 0
    fd, tmp_gz = tempfile.mkstemp(suffix=".xml.gz", dir=out_dir)
    os.close(fd)
    n = with_abs = 0
    try:
        _download(name, tmp_gz)
        with gzip.open(tmp_gz, "rb") as fh:
            n, with_abs = write_framed(parse_stream(fh), out)
    finally:
        if os.path.exists(tmp_gz):
            os.remove(tmp_gz)
    return name, n, with_abs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="corpus/pubmed")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--files", default="", help="1-based range like 1-3, or empty for all")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):  # leftovers from an interrupted run
        if f.endswith(".tmp") or f.endswith(".xml.gz") or f.endswith(".tmp.npy"):
            os.remove(os.path.join(a.out, f))
    files = list_files()
    if a.files:
        lo, _, hi = a.files.partition("-")
        files = files[int(lo) - 1 : int(hi or lo)]
    todo = [f for f in files if not os.path.exists(os.path.join(a.out, f.replace(".xml.gz", ".frames.npy")))]
    print(f"{len(files)} files, {len(todo)} to do", flush=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(process_file, f, a.out): f for f in todo}
        for fu in as_completed(futs):
            try:
                name, n, wa = fu.result()
                done += 1
                rate = done / max(1e-9, time.time() - t0) * 3600
                print(f"{done}/{len(todo)} {name} recs={n} abs={wa} ({rate:.0f} files/h)", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"FAILED {futs[fu]}: {e}", flush=True)


if __name__ == "__main__":
    main()
