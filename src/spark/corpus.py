"""Read the zstd JSONL shards written by spark.ingest."""
from __future__ import annotations

import glob
import io
import json
import os
from typing import Iterator

import zstandard as zstd


def shard_paths(corpus_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(corpus_dir, "*.jsonl.zst")))


def read_shard(path: str) -> Iterator[dict]:
    with open(path, "rb") as fh:
        reader = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh, read_across_frames=True), encoding="utf-8")
        for line in reader:
            if line.strip():
                yield json.loads(line)


def iter_corpus(corpus_dir: str) -> Iterator[dict]:
    for p in shard_paths(corpus_dir):
        yield from read_shard(p)


def reframe(path: str) -> None:
    """Convert a legacy single-stream shard into the framed format (no re-download)."""
    from .ingest import write_framed

    recs = list(read_shard(path))
    write_framed(iter(recs), path)


def iter_frames(path: str):
    """Yield (frame_no, records) for a framed shard."""
    import numpy as np

    offs = np.load(path.replace(".jsonl.zst", ".frames.npy"))
    size = os.path.getsize(path)
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as fh:
        for i, o in enumerate(offs):
            end = offs[i + 1] if i + 1 < len(offs) else size
            fh.seek(int(o))
            raw = dctx.decompress(fh.read(int(end - o)))
            yield i, [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
