import pytest
import json
import os

from spark.corpus import iter_frames, read_shard
from spark.evaluate import check_t1_record, check_t2_record, rr
from spark.index_build import build_bm25, finalize
from spark.ingest import write_framed
from spark.search import Corpus, clean_query
from spark.task1 import submission_record as sub1, title_match
from spark.task2 import split_sentences, support

RECS = [
    {"pmid": "100", "title": "Identification of a specific telomere terminal transferase activity in Tetrahymena extracts",
     "abstract": "We have found a novel activity in Tetrahymena cell free extracts that adds repeats onto telomeres. It requires DNA primers.",
     "year": 1985, "journal": "Cell", "pubtypes": ["Journal Article"], "mesh": ["Telomere"], "keywords": [],
     "pmcid": "", "doi": "", "authors": ["Greider CW", "Blackburn EH"], "refs": []},
    {"pmid": "200", "title": "Telomerase in cancer: a review", "abstract": "Telomerase is active in most cancers.",
     "year": 2010, "journal": "Rev", "pubtypes": ["Journal Article", "Review"], "mesh": [], "keywords": [],
     "pmcid": "PMC1", "doi": "", "authors": ["Smith J"], "refs": ["100"]},
    {"pmid": "300", "title": "Insulin and muscle glucose uptake", "abstract": "Insulin increased glucose uptake. However, lactate did not.",
     "year": 1999, "journal": "J", "pubtypes": ["Journal Article"], "mesh": [], "keywords": [],
     "pmcid": "", "doi": "", "authors": ["Doe A"], "refs": ["100"]},
]


def _corpus(tmp_path):
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    write_framed(iter(RECS * 1), str(cdir / "s1.jsonl.zst"))
    idx = str(tmp_path / "idx")
    build_bm25(str(cdir), idx, heap_gb=0.1, threads=1, commit_every=10)
    finalize(str(cdir), idx)
    return Corpus(idx, str(cdir))


def test_framed_roundtrip(tmp_path):
    p = str(tmp_path / "x.jsonl.zst")
    write_framed(iter(RECS * 200), p)
    assert sum(1 for _ in read_shard(p)) == 600
    frames = list(iter_frames(p))
    assert len(frames) == 3 and sum(len(r) for _, r in frames) == 600


def test_bm25_lookup_and_cites(tmp_path):
    c = _corpus(tmp_path)
    assert c.num_docs == 3
    hits = c.bm25(clean_query("Which paper reported the discovery of telomerase telomere terminal transferase?"), 5)
    assert hits[0].pmid == 100
    assert c.get(300).title.startswith("Insulin")
    assert c.citations(100) == 2
    assert [d.pmid for d in c.bm25("telomerase", 5, year_range=(2000, 2100))] == [200]
    hits = c.bm25("Greider telomere", 5, fields=["title", "authors"])
    assert hits[0].pmid == 100


def test_clean_query_drops_meta_words():
    q = clean_query("What was the landmark paper that demonstrated CRISPR-Cas9 genome editing?")
    assert "landmark" not in q and "paper" not in q and "CRISPR-Cas9" in q


def test_title_match():
    assert title_match("Identification of a specific telomere terminal transferase activity",
                       RECS[0]["title"]) > 0.7
    assert title_match("Insulin signalling", RECS[0]["title"]) < 0.3


def test_rr_and_t1_format():
    assert rr(["5", "100"], ["100"]) == 0.5
    assert rr([], "Unanswerable") == 1.0 and rr(["1"], "Unanswerable") == 0.0
    rec = sub1({"metadata": {"info_need_id": "PMT1_1", "info_need": "q"}}, [100, 200], "t", "s", 1)
    assert rec["response"] == ["PMID: 100", "PMID: 200"]
    assert check_t1_record(rec) == []
    assert check_t1_record({"metadata": {}, "response": ["100"]})


def test_sentences_and_support():
    s = split_sentences("Insulin increased glucose uptake (Fig. 2). However, lactate did not. et al. are fine.")
    assert s[0].startswith("Insulin") and any(x.startswith("However") for x in s)
    assert support("Insulin increased glucose uptake in muscle.", "Insulin increased glucose uptake.") > 0.6
    assert support("Telomerase drives cancer.", "Insulin increased glucose uptake.") == 0.0


def test_t2_format_checker():
    good = {"metadata": {"team_id": "t", "submission_id": "s", "info_need_id": "PMT2_1", "info_need": "q"},
            "response_str": "A happens [1].\nReferences\n[1] X. PMID: 1.",
            "sentences": [{"sentence1": {"text": "A happens.", "supported_citations": ["1"]}}],
            "references": [{"reference_id": "1", "ref_excerpt": "A happens.", "record_id": "PMID: 1"}]}
    assert check_t2_record(good) == []
    bad = json.loads(json.dumps(good))
    bad["sentences"][0]["sentence1"]["supported_citations"] = ["2"]
    assert check_t2_record(bad)
    un = {"metadata": good["metadata"], "response_str": "Unanswerable"}
    assert check_t2_record(un) == []


def test_samples_present():
    root = os.path.dirname(os.path.dirname(__file__))
    path = os.path.join(root, "data/samples/task1_sample.jsonl")
    if not os.path.exists(path):
        pytest.skip("official sample files are not in the public repo (see README, Data)")
    lines = open(path).read().splitlines()
    assert len(lines) == 6


def test_unicode_line_separator_in_text(tmp_path):
    p = str(tmp_path / "u.jsonl.zst")
    rec = dict(RECS[0], abstract="before\u2028after\x85end")
    write_framed(iter([rec, RECS[1]]), p)
    (_, recs), = list(iter_frames(p))
    assert len(recs) == 2 and recs[0]["abstract"] == "before\u2028after\x85end"


def test_bogus_ref_pmids_are_dropped():
    from spark.index_build import _pmid

    assert _pmid("12345") == 12345
    assert _pmid("2635393000000000") == 0
    assert _pmid("abc") == 0 and _pmid(None) == 0 and _pmid("0") == 0



def test_readonly_index_opens(tmp_path):
    import os

    _corpus(tmp_path)
    idx = tmp_path / "idx"
    for p in idx.rglob("*"):
        if p.name.startswith(".tantivy-"):
            p.unlink()
    for p in [idx, *idx.rglob("*")]:
        os.chmod(p, 0o555 if p.is_dir() else 0o444)
    try:
        c = Corpus(str(idx), str(tmp_path / "corpus"))
        assert c.bm25("telomerase", 5)[0].pmid in (100, 200)
    finally:
        for p in [idx, *idx.rglob("*")]:
            os.chmod(p, 0o755 if p.is_dir() else 0o644)


def test_rare_terms_and_cited_and_query(tmp_path):
    c = _corpus(tmp_path)
    rare = c.rare_terms("Which paper won the Nobel prize for telomerase in Tetrahymena?", 3)
    assert rare and all(t not in ("nobel", "prize", "paper") for _, t in rare)
    assert c.all_terms_by_cites(["tetrahymena", "extracts"], k=5) == [100]


def _bare_task2(**kw):
    from spark.task2 import Task2

    t = Task2.__new__(Task2)  # skip model loading
    t.n_docs, t.per_doc, t.n_ev, t.min_support, t.unans_ce, t.llm = 12, 2, 12, 0.35, -4.0, None
    t.rec_w, t.merge = kw.get("rec_w", 0.08), kw.get("merge", "kw")
    return t


class _ZeroCE:
    def score(self, q, texts):
        import numpy as np

        return np.zeros(len(texts))


def test_t2_pool_keeps_the_question_query_score_for_shared_papers():
    from spark.search import Doc

    by_q = [Doc(pmid=i, abstract="x", year=2015, bm25=100.0 - i) for i in range(1, 101)]
    by_kw = [Doc(pmid=100, abstract="x", year=2015, bm25=1000.0)] + [Doc(pmid=200 + i, abstract="x", year=2015,
                                                                         bm25=50.0) for i in range(5)]

    class C:
        def bm25(self, text, k, year_range=None, **_):
            return by_kw if text == "kw terms" else by_q

    t = _bare_task2(rec_w=0.0, merge="q")
    t.c, t.ce = C(), _ZeroCE()
    got = {d.pmid for d, _ in t.rank("What is known about x?", "kw terms")}
    # pmid 100 is last by the question query (score 0) and stays out of the head of 80
    assert len(got) == 80 and 100 not in got and 1 in got
    t.merge = "kw"  # the keyword query's score (1000) wins and lifts it into the head
    assert 100 in {d.pmid for d, _ in t.rank("What is known about x?", "kw terms")}


def test_t2_diag_scores_gold_in_the_top_per_set(capsys):
    from spark.search import Doc

    docs = [Doc(pmid=i, abstract="x", year=2010 + i, bm25=50.0 - i) for i in range(1, 21)]

    class C:
        def bm25(self, text, k, year_range=None, **_):
            return docs

    class CE:
        def score(self, q, texts):
            import numpy as np

            return np.arange(len(texts), 0, -1, dtype=float)  # keeps BM25 order: pmid 1 best

    from spark.task2 import diag

    t = _bare_task2()
    t.c, t.ce, t.keywords = C(), CE(), lambda q: ""
    recs = [{"id": "a", "set": "dev", "q": "Q one?", "gold": [1, 2]},
            {"id": "b", "set": "heldout", "q": "Q two?", "gold": [1, 20], "exclude": [1]}]
    diag(t, recs, [0.0])
    line = capsys.readouterr().out.strip()
    # dev: both gold in the top 12 -> 1.0; held-out: pmid 1 excluded, pmid 20 ranks last -> 0/2
    assert line == "DIAG rec_w=0.00 merge=kw  dev: 1.000 (n=1)  heldout: 0.000 (n=1)"
