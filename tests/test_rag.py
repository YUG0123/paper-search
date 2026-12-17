import pandas as pd
from src.rag import (build_audit, evaluate_answer, build_context, cohen_kappa, is_abstention, parse_citations, run_rag_eval,
                     score_audit, split_claims, strip_citations, summarize)

DOCS = [
    {"id": "p1", "title": "Attention for translation", "abstract": "We use attention for neural machine translation."},
    {"id": "p2", "title": "Speech models", "abstract": "A model for speech recognition."},
    {"id": "p3", "title": "Fraud graphs", "abstract": "Graph networks detect fraud."},
]


class Resp:
    def __init__(self, t):
        self.content = [type("B", (), {"text": t})()]


class StubGen:
    """Pretends to be an LLM that writes a cited answer. Uses the messages.create interface."""
    def __init__(self, answer):
        self.answer, self.messages = answer, self

    def create(self, **kw):
        return Resp(self.answer)


class StubJudge:
    """Says SUPPORTED when the claim mentions 'translation'."""
    def __init__(self):
        self.messages = self

    def create(self, **kw):
        prompt = kw["messages"][0]["content"]
        claim = prompt.split("Claim:")[1].split("\n")[0]
        return Resp("SUPPORTED" if "translation" in claim else "UNSUPPORTED")


def test_parse_citations():
    valid, invalid = parse_citations("A [1]. B [2, 3][9].", 3)
    assert valid == [1, 2, 3] and invalid == [9]


def test_strip_and_split():
    assert strip_citations("Attention helps [1][2].") == "Attention helps."
    assert len(split_claims("One claim [1]. Another claim [2]. Third.")) == 3


def test_abstention_detection():
    assert is_abstention("The retrieved papers do not answer this question.")
    assert not is_abstention("Attention helps translation [1].")


def test_build_context_numbers_papers():
    ctx = build_context(DOCS)
    assert ctx.startswith("[1] Attention for translation") and "[3] Fraud graphs" in ctx


def run(answer, gold="p1"):
    qs = [{"qid": "q1", "question": "how does attention help?", "gold_id": gold}]
    return run_rag_eval(qs, lambda q: DOCS, StubGen(answer), StubJudge(), k=3, verbose=False)


def test_pipeline_metrics():
    recs = run("Attention improves translation [1]. It also helps speech [2]. A claim with no citation.")
    s = summarize(recs)
    assert s["citation_rate"] == 2 / 3
    assert s["faithfulness_judge"] == 0.5        # claim 1 supported, claim 2 not
    assert s["valid_citation_rate"] == 1.0
    assert s["context_recall"] == 1.0 and s["cited_gold_rate"] == 1.0


def test_invalid_citation_is_counted():
    s = summarize(run("Attention improves translation [1]. Something [7]."))
    assert s["valid_citation_rate"] == 0.5


def test_abstention_counts():
    s = summarize(run("The retrieved papers do not answer this question."))
    assert s["abstain_rate"] == 1.0


def test_gold_not_in_context_or_not_cited():
    s = summarize(run("Attention improves translation [1].", gold="not-there"))
    assert s["context_recall"] == 0.0
    s2 = summarize(run("Speech is covered [2].", gold="p1"))
    assert s2["cited_gold_rate"] == 0.0


def test_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9


def test_audit_roundtrip(tmp_path):
    recs = run("Attention improves translation [1]. It also helps speech [2].")
    audit = build_audit(recs, size=10)
    assert len(audit) == 2 and set(audit.columns) >= {"claim", "evidence", "judge", "human_label"}
    audit["human_label"] = ["S" if j == "SUPPORTED" else "U" for j in audit["judge"]]  # a perfectly agreeing human
    path = str(tmp_path / "audit.csv")
    audit.to_csv(path, index=False)
    r = score_audit(path)
    assert r["judge_vs_human_accuracy"] == 1.0 and r["labeled_claims"] == 2


def test_lone_citation_is_glued_to_previous_sentence():
    claims = split_claims("Attention improves translation. [1] It also helps speech. [2][3]")
    assert claims == ["Attention improves translation [1].", "It also helps speech [2][3]."]


def test_pure_citation_never_becomes_a_claim():
    ev = evaluate_answer("[1] Attention improves translation [1].", DOCS, StubJudge(), "m")
    assert all(any(ch.isalpha() for ch in c["text"].replace("[", "")) for c in ev["claims"])
    assert len(ev["claims"]) >= 1


def test_citation_after_period_is_judged_with_its_claim():
    recs = run("Attention improves translation. [1] It also helps speech. [2]")
    s = summarize(recs)
    assert s["citation_rate"] == 1.0 and s["claims_judged"] == 2 and s["faithfulness_judge"] == 0.5


def test_audit_keeps_earlier_labels(tmp_path):
    recs = run("Attention improves translation [1]. It also helps speech [2].")
    first = build_audit(recs, size=10)
    first["human_label"] = ["S", "U"]
    path = str(tmp_path / "old.csv")
    first.to_csv(path, index=False)
    again = build_audit(recs, size=10, keep=path)
    assert sorted(again["human_label"]) == ["S", "U"] and len(again) == 2


def test_audit_does_not_carry_a_label_to_changed_evidence(tmp_path):
    recs = run("Attention improves translation [1]. It also helps speech [2].")
    first = build_audit(recs, size=10)
    first["human_label"] = ["S", "S"]
    first["evidence"] = "something else entirely"      # pretend the cited evidence was different back then
    path = str(tmp_path / "old.csv")
    first.to_csv(path, index=False)
    again = build_audit(recs, size=10, keep=path)
    assert (again["human_label"] == "").all()


def test_citation_as_grammatical_subject_is_not_moved():
    claims = split_claims("It is hard to compare. [1] extends the benchmark to analyze control policies. Therefore it helps.")
    assert claims == ["It is hard to compare.", "[1] extends the benchmark to analyze control policies.", "Therefore it helps."]


def test_trailing_citation_at_the_very_end():
    assert split_claims("First claim. Second claim. [1]") == ["First claim.", "Second claim [1]."]
