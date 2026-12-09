"""Fixed, deterministic benchmark used to judge changes. Small on purpose (phone friendly), so gains are modest and
a green result means 'did not get worse on these checks', not 'is better in general'."""
import json
import tempfile

CORPUS = [
 "Photosynthesis: plants absorb sunlight with chlorophyll in chloroplasts and convert carbon dioxide and water into glucose and oxygen.",
 "Plant roots absorb water and mineral nutrients from soil, while xylem vessels carry the water upward to the leaves.",
 "Stomata are tiny pores on leaf surfaces that open to let carbon dioxide enter and release water vapor through transpiration.",
 "Seeds germinate when moisture and warmth activate the embryo, which grows a root first and then a shoot toward light.",
 "Plate tectonics describes how Earth's rigid lithosphere is broken into plates that move slowly over the softer asthenosphere.",
 "Earthquakes occur when stress built up along a fault line is suddenly released as seismic waves.",
 "Volcanoes form where magma rises through the crust, often at subduction zones or above mantle hot spots.",
 "Sedimentary rocks form when layers of sand, mud and shells are compressed and cemented over millions of years.",
 "Electric current is the flow of charge through a conductor, measured in amperes.",
 "Ohm's law states that voltage equals current multiplied by resistance in a simple circuit.",
 "A transformer changes alternating voltage using two coils of wire wound around a shared iron core.",
 "Capacitors store energy in an electric field between two plates separated by an insulator.",
 "The human heart has four chambers: two atria receive blood and two ventricles pump it out to the lungs and body.",
 "Red blood cells carry oxygen using hemoglobin, an iron-containing protein.",
 "Arteries carry blood away from the heart under high pressure, while veins return blood at lower pressure.",
 "Insulin is a hormone made by the pancreas that lowers blood sugar by helping cells take up glucose.",
 "The Roman Republic was governed by elected magistrates and a senate before Augustus became the first emperor in 27 BC.",
 "Roman roads connected the empire, allowing legions, merchants and messengers to travel quickly across provinces.",
 "The Roman aqueducts carried fresh water into cities using gravity and carefully graded stone channels.",
 "The Western Roman Empire collapsed in 476 AD when the last emperor was deposed by Odoacer.",
 "A hash table stores key value pairs and finds entries quickly by computing an index from the key.",
 "A binary search repeatedly halves a sorted list to find a target in logarithmic time.",
 "A stack is a last in first out structure, while a queue is first in first out.",
 "Recursion solves a problem by having a function call itself on smaller inputs until a base case is reached.",
]
QUERIES = [("how do plants make glucose from sunlight", 0), ("which pores let leaves release water vapor", 2),
           ("what causes earthquakes along faults", 5), ("how do volcanoes form from magma", 6),
           ("relationship between voltage current resistance", 9), ("how does a transformer change voltage", 10),
           ("which chambers pump blood to the lungs", 12), ("what protein carries oxygen in red blood cells", 13),
           ("what hormone lowers blood sugar", 15), ("when did the Roman Empire in the west collapse", 19),
           ("how did aqueducts carry water into cities", 18), ("how does binary search find a target in a sorted list", 21)]
NO_ANSWER = ["best pizza recipe tonight", "stock market crash causes", "football world cup winner", "how to train a puppy",
             "water system process", "energy system problem"]


def _stores(min_overlap):
    from database.db import connect
    from memory.documents.store import DocumentStore
    from memory.knowledge.store import KnowledgeStore
    tmp = tempfile.mkdtemp(prefix="noorx-bench-")
    conn = connect(":memory:")
    docs = DocumentStore(conn, tmp); docs.min_overlap = min_overlap
    kn = KnowledgeStore(conn)
    for t in CORPUS:
        docs.add("b.txt", t.encode(), "bench", evidence="benchmark", source_url="bench")
        kn.add("", t, "fact")
    return conn, docs, kn


def eval_retrieval(min_overlap=2):
    conn, docs, kn = _stores(min_overlap)
    ok = 0
    for q, idx in QUERIES:
        got = [h["text"] for h in docs.search(q, 3)]
        ok += 1 if CORPUS[idx] in got else 0
    for q in NO_ANSWER:
        ok += 1 if not docs.search(q, 3) else 0
    conn.close()
    return ok / (len(QUERIES) + len(NO_ANSWER))


def eval_linking(threshold=0.15):
    """F1 of 'link these two items?' decisions; items in the same topic group (4 per group) are truly related."""
    from memory.knowledge.store import tokens
    sets = [set(tokens(t)) for t in CORPUS]
    tp = fp = fn = 0
    for i in range(len(CORPUS)):
        for j in range(i + 1, len(CORPUS)):
            u = sets[i] | sets[j]
            pred = bool(u) and len(sets[i] & sets[j]) / len(u) >= threshold
            truth = i // 4 == j // 4
            tp += pred and truth; fp += pred and not truth; fn += (not pred) and truth
    return (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0


def eval_reader():
    """NOOR READER on the fixed benchmark: answerable questions must quote the right sentence; unanswerable ones must abstain."""
    from intelligence import native_reader as nr
    conn, docs, kn = _stores(2)
    ok, failed = 0, []
    for q, idx in QUERIES:
        r = nr.answer(q, kn.search(q, 4), docs.search(q, 4))
        good = (not r["abstained"]) and any(e["sentence"] in CORPUS[idx] for e in r["evidence"])
        ok += good
        if not good: failed.append(q)
    for q in NO_ANSWER:
        good = nr.answer(q, kn.search(q, 4), docs.search(q, 4))["abstained"]
        ok += good
        if not good: failed.append(q)
    conn.close()
    return ok, len(QUERIES) + len(NO_ANSWER), failed


OBJECTIVES = {"docs.min_overlap": eval_retrieval, "learn.link_threshold": eval_linking}


def invariants_ok():
    from database.db import connect
    from intelligence.learning.evaluation import Evaluator
    conn, docs, kn = _stores(2)
    r = Evaluator(conn, kn, docs, __import__("brain.models.base", fromlist=["x"]).NoModelProvider()).invariants_suite()
    conn.close()
    return r["score"] == 1.0


def run_all():
    """Used by the sandbox gate (python -m intelligence.evolution.bench_cli)."""
    from database.db import connect
    from intelligence.learning.evaluation import Evaluator
    from brain.models.base import NoModelProvider
    conn, docs, kn = _stores(2)
    ev = Evaluator(conn, kn, docs, NoModelProvider())
    out = {"math": ev.math_suite()["score"], "invariants": ev.invariants_suite()["score"], "retrieval": eval_retrieval(2),
           "linking_f1": eval_linking(0.15), "knowledge_search": _knowledge_recall(kn),
           "reader": eval_reader()[0] / eval_reader()[1]}
    conn.close()
    return out


def _knowledge_recall(kn):
    hit = 0
    for q, idx in QUERIES:
        hit += 1 if any(h["content"] == CORPUS[idx] for h in kn.search(q, 3)) else 0
    return hit / len(QUERIES)
