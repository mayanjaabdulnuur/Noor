"""Research analysis. Everything here is either extractive (quotes from sources) or an explicit algorithm.
Nothing is invented: model text is accepted only with valid source citations."""
import re
from memory.knowledge.store import tokens

OPEN_CUES = ("remains unclear", "remain unclear", "open question", "not well understood", "poorly understood", "unresolved",
             "remains unknown", "remain unknown", "yet to be", "remains to be", "future work", "future research", "no consensus",
             "lack of", "limitation", "unknown")
CITE = re.compile(r"\[S(\d+)\]")


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if len(s.strip()) > 20]


def open_questions(sources, per_source=2):
    """Verbatim sentences from source abstracts that signal gaps. Extractive, not generated."""
    out = []
    for i, s in enumerate(sources, 1):
        n = 0
        for sent in sentences(s["abstract"]):
            if any(c in sent.lower() for c in OPEN_CUES):
                out.append({"source": i, "sentence": sent}); n += 1
                if n >= per_source:
                    break
    return out


def key_terms(sources, n=10):
    df, tf = {}, {}
    for s in sources:
        toks = tokens(s["title"] + " " + s["abstract"])
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
    shared = [t for t in df if df[t] >= 2]
    shared.sort(key=lambda t: (-df[t], -tf[t], t))
    return [{"term": t, "sources": df[t], "count": tf[t]} for t in shared[:n]]


def similar_pairs(sources, top=5):
    sets = [set(tokens(s["title"] + " " + s["abstract"])) for s in sources]
    pairs = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = sets[i] | sets[j]
            if u:
                pairs.append({"a": i + 1, "b": j + 1, "jaccard": round(len(sets[i] & sets[j]) / len(u), 3)})
    return sorted(pairs, key=lambda p: -p["jaccard"])[:top]


def validate_citations(text, n_sources):
    """Mark citations to non-existent sources. Returns (text, invalid_ids, valid_count)."""
    invalid, valid = [], 0
    def fix(m):
        nonlocal valid
        k = int(m.group(1))
        if 1 <= k <= n_sources:
            valid += 1; return m.group(0)
        invalid.append(k); return f"[S{k}: INVALID]"
    return CITE.sub(fix, text), invalid, valid


def numbered_sources(sources, maxlen=700):
    return "\n\n".join(f"[S{i}] {s['title']} ({s['source_name']}, {s['published'] or 'n.d.'}; {s['evidence']})\n{s['abstract'][:maxlen]}"
                       for i, s in enumerate(sources, 1))


def render_report(question, sources, state, project_id):
    L = [f"# Research report P{project_id}", "", f"**Question:** {question}", "",
         "> Epistemic notice: sources below are records retrieved from approved services, with their evidence level. "
         "Nothing here is promoted to 'established fact' automatically. Items marked model-generated are unverified.", "",
         f"## Sources ({len(sources)})", ""]
    if not sources:
        L.append("_No sources were found._")
    for i, s in enumerate(sources, 1):
        L += [f"**[S{i}]** {s['title']}", f"- {s['source_name']} | {s['source_ref']} | {s['published'] or 'date unknown'}",
              f"- Evidence level: {s['evidence']}", f"- Authors: {s['authors'] or 'unknown'}", f"- URL: {s['url']}", ""]
    L += ["## Possible gaps / open questions (verbatim sentences from the sources)", ""]
    oq = state.get("open_questions", [])
    L += [f"- [S{o['source']}] \"{o['sentence']}\"" for o in oq] or ["_No explicit gap statements detected in the abstracts._"]
    L += ["", "## Terms shared across sources", ""]
    L += [f"- {t['term']} (in {t['sources']} sources)" for t in state.get("terms", [])] or ["_Not enough sources to compare._"]
    L += ["", "## Most similar source pairs (word-overlap measure, not a judgement of agreement)", ""]
    L += [f"- [S{p['a']}] ~ [S{p['b']}]: {p['jaccard']}" for p in state.get("pairs", [])] or ["_None._"]
    L += ["", "## Model synthesis (model-generated; citations validated)", ""]
    L.append(state.get("synthesis") or f"_{state.get('synthesis_note', 'No model synthesis was produced.')}_")
    L += ["", "## Hypotheses (model-generated, UNVERIFIED)", ""]
    L += [f"- {h}" for h in state.get("hypotheses", [])] or ["_None produced._"]
    if state.get("errors"):
        L += ["", "## Access problems", ""] + [f"- {e}" for e in state["errors"]]
    return "\n".join(L) + "\n"
