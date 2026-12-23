"""Container entrypoint.

  spark task1    --questions /data/in/questions.jsonl --out /data/out/task1.jsonl [--team-id T --submission-id S]
  spark task2    --questions /data/in/questions.jsonl --out /data/out/task2.jsonl
  spark validate --task 1|2 --run file.jsonl            # format sanity check of a submission file
  spark evaluate t1|t2 ...                               # local metrics (see spark.evaluate)
  spark build-index                                      # ingest + index from the NCBI FTP (needs network)
  spark selftest                                         # offline end-to-end check on the bundled sample index
"""
from __future__ import annotations

import json
import os
import sys


def _validate(argv: list[str]) -> int:
    import argparse

    from .evaluate import check_t1_record, check_t2_record

    ap = argparse.ArgumentParser(prog="spark validate")
    ap.add_argument("--task", choices=["1", "2"], required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    chk = check_t1_record if a.task == "1" else check_t2_record
    bad = n = 0
    with open(a.run, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            n += 1
            try:
                errs = chk(json.loads(line))
            except json.JSONDecodeError as e:
                errs = [f"invalid JSON: {e}"]
            if errs:
                bad += 1
                print(f"line {ln}: {errs[:3]}")
    print(f"{n} records, {bad} with errors")
    return 1 if bad or not n else 0


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd, argv = sys.argv[1], sys.argv[2:]
    os.environ.setdefault("SPARK_MODELS", "/app/models")
    if cmd == "task1":
        from . import task1

        sys.argv = ["task1"] + argv
        task1.main()
    elif cmd == "task2":
        from . import task2

        sys.argv = ["task2"] + argv
        task2.main()
    elif cmd == "validate":
        return _validate(argv)
    elif cmd == "evaluate":
        from . import evaluate

        sys.argv = ["evaluate"] + argv
        evaluate.main()
    elif cmd == "build-index":
        from . import index_build, ingest

        sys.argv = ["ingest"] + [a for a in argv if a.startswith("--workers") or a.startswith("--out")]
        ingest.main()
        sys.argv = ["index_build", "bm25"]
        index_build.main()
        sys.argv = ["index_build", "finalize"]
        index_build.main()
    elif cmd == "selftest":
        from .selftest import run

        return run()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
