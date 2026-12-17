"""RAG: answer a question from retrieved papers, with citations, then check the answer is faithful.

Pipeline:   question -> retrieve top-k papers -> LLM writes a short answer citing [1]..[k]
            -> split into claims -> a judge checks each cited claim against the cited abstract(s).

Metrics (see summarize):
  context_recall     the paper the question came from is among the retrieved papers
  citation_rate      share of answer sentences that cite a paper
  valid_citation     share of citation marks that point to a paper that exists ([7] when k=5 is invalid)
  faithfulness       share of cited claims the judge says the cited abstracts support
  cited_gold         the answer actually cites the source paper (when it was retrieved)
  abstain_rate       the model said the papers do not answer the question
"""
import random
import re
import time

import pandas as pd

MAX_ABSTRACT_CHARS = 1000

ANSWER_PROMPT = """Answer the question using ONLY the numbered papers below.
Rules:
- Write 2 to 4 sentences.
- After every claim, cite the supporting paper like [1] (use [1][2] if two papers support it).
- Use only information stated in the papers. If they do not contain the answer, reply exactly: The retrieved papers do not answer this question.

Papers:
{context}

Question: {question}
Answer:"""

JUDGE_PROMPT = """You are checking whether a claim is supported by a paper abstract.

Abstract(s):
{abstracts}

Claim: {claim}

Is the claim directly supported by the abstract(s) above? Do not use outside knowledge.
Answer with exactly one word: SUPPORTED or UNSUPPORTED."""

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_ABSTAIN = ("do not answer", "does not answer", "not answer this question", "do not contain",
            "does not contain", "cannot answer", "not enough information", "no relevant")


def build_context(docs):
    return "\n\n".join(f"[{i}] {d['title']}\n{d['abstract'][:MAX_ABSTRACT_CHARS]}" for i, d in enumerate(docs, 1))


def _ask(client, prompt, max_tokens, model):
    """Works with the free open-model client (generate_text) and the Anthropic client (messages.create)."""
    if hasattr(client, "generate_text"):
        return client.generate_text(prompt, max_tokens)
    resp = client.messages.create(model=model, max_tokens=max_tokens,
                                  messages=[{"role": "user", "content": prompt}])
    return resp.content[0].text.strip()


def parse_citations(text, k):
    """Return (valid_marks, invalid_marks): every number inside [..] marks, split by whether it is in 1..k."""
    valid, invalid = [], []
    for m in _CITE.finditer(text):
        for n in m.group(1).split(","):
            n = int(n)
            (valid if 1 <= n <= k else invalid).append(n)
    return valid, invalid


def strip_citations(text):
    text = re.sub(r"\s+", " ", _CITE.sub("", text)).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", text)


def _has_text(s):
    return bool(re.search(r"[A-Za-z0-9]", strip_citations(s)))


_CITE_RUN = r"(?:\[\d+(?:\s*,\s*\d+)*\])(?:\s*\[\d+(?:\s*,\s*\d+)*\])*"


def split_claims(answer):
    """Split an answer into sentences, each keeping its own citations.
    Models often write "... translation. [1] Next sentence", with the citation AFTER the full stop. By convention that
    citation belongs to the sentence before it, so it is moved in front of the full stop ("translation [1].").
    (Genuinely ambiguous when the next sentence starts with a capital letter; we follow the convention.)"""
    # Move the citation only when it is a trailing citation: followed by a new sentence (capital letter) or the end.
    # In "... problem. [1] extends the benchmark ..." the [1] is the grammatical subject of the next sentence
    # (a lowercase word follows), so it stays where it is.
    text = re.sub(r"([.!?])\s*(" + _CITE_RUN + r")(?=\s+[A-Z]|\s*$)", r" \2\1", answer.strip())
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", text) if p.strip()]
    claims = []
    for p in parts:
        if not _has_text(p) and claims:  # safety net: a part that is only citation marks
            claims[-1] += " " + p
        else:
            claims.append(p)
    return claims


def is_abstention(answer):
    a = answer.lower()
    return any(p in a for p in _ABSTAIN)


def judge_claim(client, model, claim, abstracts):
    reply = _ask(client, JUDGE_PROMPT.format(abstracts=abstracts, claim=claim), 8, model)
    return reply.strip().upper().startswith("SUPPORTED")


def evaluate_answer(answer, docs, judge_client, judge_model):
    k = len(docs)
    if is_abstention(answer):
        return {"abstained": True, "claims": []}
    claims = []
    for sent in split_claims(answer):
        if not _has_text(sent):  # nothing but citation marks: not a claim
            continue
        valid, invalid = parse_citations(sent, k)
        cited = sorted(set(valid))
        supported, evidence = None, ""
        if cited:
            evidence = "\n\n".join(f"[{i}] {docs[i - 1]['title']}. {docs[i - 1]['abstract'][:MAX_ABSTRACT_CHARS]}"
                                   for i in cited)
            supported = judge_claim(judge_client, judge_model, strip_citations(sent), evidence)
        claims.append({"text": sent, "cited": cited, "valid_marks": len(valid), "invalid_marks": len(invalid),
                       "supported": supported, "evidence": evidence})
    return {"abstained": False, "claims": claims}


def run_rag_eval(questions, retrieve_fn, gen_client, judge_client, k=5, gen_model=None, judge_model=None,
                 max_answer_tokens=250, verbose=True):
    """questions: [{"qid", "question", "gold_id"}]; retrieve_fn(question) -> top-k docs [{"id","title","abstract"}]."""
    records = []
    for n, q in enumerate(questions, 1):
        t0 = time.time()
        docs = retrieve_fn(q["question"])[:k]
        prompt = ANSWER_PROMPT.format(context=build_context(docs), question=q["question"])
        answer = _ask(gen_client, prompt, max_answer_tokens, gen_model)
        latency = time.time() - t0
        ev = evaluate_answer(answer, docs, judge_client, judge_model)
        gold_pos = [i for i, d in enumerate(docs, 1) if d["id"] == q["gold_id"]]
        cited_gold = bool(gold_pos) and any(gold_pos[0] in c["cited"] for c in ev["claims"])
        records.append({"qid": q["qid"], "question": q["question"], "gold_id": q["gold_id"],
                        "retrieved": [{"id": d["id"], "title": d["title"]} for d in docs],
                        "gold_in_context": bool(gold_pos), "answer": answer, "abstained": ev["abstained"],
                        "claims": ev["claims"], "cited_gold": cited_gold, "latency_s": round(latency, 2)})
        if verbose and n % 10 == 0:
            print(f"{n}/{len(questions)} questions done")
    return records


def summarize(records):
    answered = [r for r in records if not r["abstained"]]
    claims = [c for r in answered for c in r["claims"]]
    cited = [c for c in claims if c["cited"]]
    judged = [c for c in claims if c["supported"] is not None]
    marks_ok = sum(c["valid_marks"] for c in claims)
    marks_bad = sum(c["invalid_marks"] for c in claims)
    with_gold = [r for r in answered if r["gold_in_context"]]
    mean = lambda xs: float(sum(xs) / len(xs)) if xs else float("nan")
    return {
        "questions": len(records),
        "abstain_rate": mean([r["abstained"] for r in records]),
        "context_recall": mean([r["gold_in_context"] for r in records]),
        "citation_rate": mean([bool(c["cited"]) for c in claims]),
        "valid_citation_rate": marks_ok / (marks_ok + marks_bad) if (marks_ok + marks_bad) else float("nan"),
        "faithfulness_judge": mean([c["supported"] for c in judged]),
        "cited_gold_rate": mean([r["cited_gold"] for r in with_gold]),
        "claims_judged": len(judged),
        "mean_latency_s": mean([r["latency_s"] for r in records]),
    }


# ---------- human audit of the judge ----------
def _label_letter(series):
    return series.astype(str).str.strip().str.upper().str[:1]


def _norm(text):
    text = re.sub(r"\s+", " ", str(text)).strip().lower()
    return re.sub(r"\s+([.,;:!?])", r"\1", text)


def build_audit(records, size=40, seed=0, keep=None):
    """Random sample of judged claims for a human to label (column human_label: S = supported, U = unsupported).
    keep: path to an earlier audit.csv; rows that are still present (same question, claim AND evidence) keep their
    label, so a re-run does not throw your labeling away. A claim whose evidence changed is not carried over."""
    rows = [{"qid": r["qid"], "claim": strip_citations(c["text"]), "evidence": c["evidence"],
             "judge": "SUPPORTED" if c["supported"] else "UNSUPPORTED", "human_label": ""}
            for r in records for c in r["claims"] if c["supported"] is not None and _has_text(c["text"])]
    kept = []
    if keep is not None:
        old = pd.read_csv(keep, dtype=str).fillna("")
        old = old[_label_letter(old["human_label"]).isin(["S", "U"])]
        key = lambda q, c, e: (str(q), _norm(c), _norm(e))
        labels = {key(r.qid, r.claim, r.evidence): r.human_label for r in old.itertuples()}
        for r in rows:
            k = key(r["qid"], r["claim"], r["evidence"])
            if k in labels:
                r["human_label"] = labels[k]
                kept.append(r)
        rows = [r for r in rows if key(r["qid"], r["claim"], r["evidence"]) not in labels]
    random.Random(seed).shuffle(rows)
    return pd.DataFrame(kept + rows[:max(0, size - len(kept))])


def cohen_kappa(a, b):
    a, b = list(a), list(b)
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pa, pb = sum(a) / len(a), sum(b) / len(b)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score_audit(path):
    df = pd.read_csv(path)
    lab = _label_letter(df["human_label"])
    df = df[lab.isin(["S", "U"])].copy()
    if df.empty:
        raise ValueError("no rows have human_label S or U yet")
    human = (lab[df.index] == "S").tolist()
    judge = (df["judge"] == "SUPPORTED").tolist()
    return {"labeled_claims": len(df),
            "judge_vs_human_accuracy": sum(h == j for h, j in zip(human, judge)) / len(df),
            "cohen_kappa": cohen_kappa(human, judge),
            "human_faithfulness": sum(human) / len(df),
            "judge_faithfulness": sum(judge) / len(df),
            "judge_wrongly_supported": sum(j and not h for h, j in zip(human, judge)) / len(df)}
