"""NOOR READER: our own answer-extraction algorithm (no language model).
Given a question and retrieved sources, it finds the sentences that best answer it, quotes them with references,
reports a confidence, and ABSTAINS when nothing in the sources answers the question. It never generates new facts."""
import math
import re

from memory.knowledge.store import tokens
from research.analysis.analyze import sentences

NUM_Q = re.compile(r"\b(how many|how much|when|what year|how long|how far|how old|percentage|number of)\b", re.I)
DEF_Q = re.compile(r"^\s*(what is|what are|what's|define|who is|who was|what does)\b", re.I)
DEF_PAT = re.compile(r"\b(is|are|was|refers to|means|describes|states|defined as|called)\b", re.I)
ABSTAIN_BELOW = 0.34


def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)]
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def _stems(text):
    return [stem(t) for t in tokens(text)]


def _candidates(hits, dhits):
    out = []
    for h in hits or []:
        for s in (sentences(h["content"]) or [h["content"]]):
            out.append({"sentence": s, "ref": f"K{h['id']}", "label": h["kind"], "source": h.get("source") or "", "name": h["title"]})
    for d in dhits or []:
        for s in (sentences(d["text"]) or [d["text"]]):
            out.append({"sentence": s, "ref": f"D{d['doc_id']}#{d['idx']}", "label": "evidence: " + d["evidence"],
                        "source": d.get("source_url") or d["filename"], "name": d["filename"]})
    return out


def _cos(a, b):
    n = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / n if n else 0.0


def answer(question, hits, dhits, embedder=None, max_sentences=3):
    qt = list(dict.fromkeys(_stems(question)))
    cands = _candidates(hits, dhits)
    if not qt or not cands:
        return {"abstained": True, "confidence": "none", "evidence": []}
    sets = [set(_stems(c["sentence"])) for c in cands]
    n = len(cands)
    w = {t: (0.5 if sum(t in s for s in sets) > 0.6 * n and n >= 4 else 1.0) for t in qt}   # words found everywhere say little
    total = sum(w.values())
    qv, svecs = None, []
    if embedder:
        try:
            vs = embedder.embed([question] + [c["sentence"] for c in cands])      # one batched call
            qv, svecs = vs[0], vs[1:]
        except Exception:
            qv = None
    for i, (c, s) in enumerate(zip(cands, sets)):
        cov = sum(w[t] for t in qt if t in s) / total
        sem = max(0.0, _cos(qv, svecs[i])) if qv is not None else 0.0
        c["cov"] = max(cov, sem * 0.8) if qv is not None else cov
        bonus = 0.0
        if cov > 0.3:
            if NUM_Q.search(question) and re.search(r"\d", c["sentence"]): bonus += 0.1
            if DEF_Q.search(question) and DEF_PAT.search(c["sentence"][:120]): bonus += 0.05
        c["score"] = (0.7 * cov + 0.3 * sem if qv is not None else cov) + bonus
        c["sset"] = s
    ranked = sorted(cands, key=lambda c: -c["score"])
    best = ranked[0]
    if best["cov"] < ABSTAIN_BELOW:
        return {"abstained": True, "confidence": "none", "evidence": []}
    chosen = []
    for c in ranked:
        if len(chosen) >= max_sentences or c["cov"] < max(ABSTAIN_BELOW, best["cov"] - 0.25):
            break
        if any(len(c["sset"] & o["sset"]) / max(1, len(c["sset"] | o["sset"])) > 0.7 for o in chosen):
            continue
        chosen.append(c)
    conf = "high" if best["cov"] >= 0.8 else "medium" if best["cov"] >= 0.5 else "low"
    return {"abstained": False, "confidence": conf,
            "evidence": [{k: c[k] for k in ("sentence", "ref", "label", "source", "name")} for c in chosen]}


def format_answer(res):
    lines = [f"- “{e['sentence']}” — {e['ref']}" + (f" {e['name']}" if e["ref"].startswith("D") else "") + f" [{e['label']}]"
             + (f" (source: {e['source']})" if e["source"] else "") for e in res["evidence"]]
    return (f"Answer from your library and memory (extractive: these sentences are quoted, nothing is generated). "
            f"Confidence: {res['confidence']}.\n" + "\n".join(lines))
