"""Document understanding.
Layer 1 (always available, no model): EXTRACTIVE analysis. Every sentence it shows is quoted from the document.
Layer 2 (needs a model): summary / study questions / simple explanation, written from the document text only."""
import math
import re

from memory.documents.store import chunk_text
from memory.knowledge.store import tokens
from research.analysis.analyze import sentences, OPEN_CUES

MODES = {"summary": "Summarise", "questions": "Study questions", "explain": "Simple explanation"}


def _headings(text, limit=15):
    out = []
    for line in text.splitlines():
        t = line.strip()
        if not 3 <= len(t) <= 80 or t.endswith((".", ",", ";")):
            continue
        if re.match(r"^(#{1,4}\s+|\d+(\.\d+)*[.)]?\s+[A-Z]|(chapter|section|part)\s+\w+)", t, re.I) or (t.isupper() and len(t) > 4) or \
           (t.istitle() and len(t.split()) <= 8 and not t.endswith("?")):
            out.append(t.lstrip("# "))
        if len(out) >= limit:
            break
    return out


def extractive_analysis(text, n_sentences=5, n_terms=12):
    words = re.findall(r"\w+", text)
    toks = tokens(text)
    tf = {}
    for t in toks:
        tf[t] = tf.get(t, 0) + 1
    terms = sorted(tf, key=lambda t: (-tf[t], t))[:n_terms]
    scored = []
    for i, s in enumerate(sentences(text)):
        st = tokens(s)
        if 40 <= len(s) <= 400 and st:
            scored.append((sum(tf[t] for t in set(st)) / math.sqrt(len(st)), i, s))
    top = sorted(scored, reverse=True)[:n_sentences]
    key_sentences = [s for _, _, s in sorted(top, key=lambda x: x[1])]          # restore document order
    gaps = [s for s in sentences(text) if any(c in s.lower() for c in OPEN_CUES)][:5]
    return {"method": "extractive", "words": len(words), "characters": len(text), "reading_minutes": max(1, round(len(words) / 220)),
            "headings": _headings(text), "key_terms": [{"term": t, "count": tf[t]} for t in terms],
            "key_sentences": key_sentences, "possible_gaps": gaps,
            "note": "Extractive: every sentence above is quoted from the document. Nothing is generated."}


def format_extractive(a, title=""):
    L = [f"Analysis of {title}" if title else "Analysis",
         f"{a['words']} words, about {a['reading_minutes']} min read."]
    if a["headings"]:
        L.append("Structure: " + "; ".join(a["headings"][:8]))
    L.append("Key terms: " + ", ".join(t["term"] for t in a["key_terms"][:10]))
    L.append("Key sentences (quoted from the document):\n" + "\n".join(f"- {s}" for s in a["key_sentences"]))
    if a["possible_gaps"]:
        L.append("Statements about limits or open issues (quoted):\n" + "\n".join(f"- {s}" for s in a["possible_gaps"][:3]))
    return "\n\n".join(L)


MAP = "Summarise the following passage in at most 2 sentences. Use ONLY the passage. Add nothing from outside knowledge."
PROMPTS = {
    "summary": "Combine these partial summaries of one document into a clear summary of at most 200 words. Use ONLY the partial summaries. Do not add facts.",
    "explain": "Using ONLY the partial summaries, explain what this document is about in simple language for a beginner. Do not add outside facts.",
    "questions": "Using ONLY the passages provided, write 5 study questions with short answers. Format: 'Q1: ... A1: ...'. Every answer must come from the passages.",
}


def model_analysis(provider, text, mode="summary", max_chunks=12):
    if mode not in MODES:
        raise ValueError("mode must be one of: " + ", ".join(MODES))
    chunks = chunk_text(text, 3000)
    step = max(1, math.ceil(len(chunks) / max_chunks))
    used = chunks[::step][:max_chunks]
    ask = lambda system, body: provider.generate([{"role": "system", "content": system}, {"role": "user", "content": body}]).strip()
    if mode == "questions":
        body = "\n\n".join(f"[Passage {i}]\n{c[:2500]}" for i, c in enumerate(used[:6], 1))
        result = ask(PROMPTS["questions"], body)
    else:
        parts = [ask(MAP, c) for c in used]
        result = ask(PROMPTS[mode], "\n".join(f"- {p}" for p in parts))
    return {"text": result, "method": "model", "chunks_used": len(used), "total_chunks": len(chunks), "partial": len(used) < len(chunks)}
