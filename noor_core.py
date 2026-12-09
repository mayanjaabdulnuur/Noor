"""NOOR CORE: receives questions, detects intent, selects modules, retrieves memory and library, combines everything.
Intent detection is a keyword heuristic (replaceable later by a learned classifier)."""
from brain.models.base import ModelError
from intelligence.mathematics.noor_math import NoorMath
from intelligence.domains import domain_modules
from intelligence.memory_module import MemoryModule
from intelligence.research_module import ResearchModule
from intelligence.document_module import DocumentModule
from intelligence import native_reader

# (name, description, status, phase) status: functional | needs_model | planned
MODULE_CATALOG = [
    ("NOOR CORE", "Central coordinator: intent, routing, memory/library retrieval, response assembly", "functional", 1),
    ("NOOR MATH", "Safe arithmetic/expression solver (no symbolic algebra yet)", "functional", 1),
    ("NOOR MEMORY", "Conversations, labelled knowledge, document library with search, links", "functional", 3),
    ("NOOR RESEARCH", "Controlled search of approved sources, resumable pipeline, cited reports (needs internet; live sources not yet verified)", "functional", 3),
    ("NOOR LEARN", "Document analysis (extractive now; summaries/questions need a model), continuous indexing, auto-linking, growth tracking", "functional", 4),
    ("NOOR VISION", "Reads text in images and scanned PDFs via OCR (needs tesseract); describes photos only with a vision-capable model", "functional", 4),
    ("NOOR SCIENCE", "Science reasoning via the connected model (prompt-specialised)", "needs_model", 2),
    ("NOOR PHILOSOPHY", "Philosophical analysis via the connected model (prompt-specialised)", "needs_model", 2),
    ("NOOR TECHNOLOGY", "Technology and engineering help via the connected model (prompt-specialised)", "needs_model", 2),
    ("NOOR READER", "Our own answer-extraction algorithm: quotes the sentences in your sources that answer a question, or says it found none (no model needed)", "functional", 5),
    ("NOOR EVALUATION", "Measures math, retrieval, safety invariants and model quality; flags regressions", "functional", 4),
    ("NOOR EVOLUTION", "Tested, sandboxed self-improvement", "planned", 5),
]

SYSTEM_PROMPT = (
    "You are NOOR X, a research and learning assistant. Be accurate. Clearly separate established facts, "
    "theories, hypotheses and speculation. Never invent citations or research findings; say when you do not know."
)

NO_MODEL_TEXT = (
    "No language model is connected, so I can't answer open-ended questions yet. "
    "I can do arithmetic (try: 12*(3+4)^2), store notes (try: remember that water boils at 100 C at sea level), "
    "search your knowledge and documents, and run research (try: research: small language model training). "
    "To enable full answers, connect a local model (see README, 'Connecting a model')."
)


def _snippet(text, n=400):
    c = text.replace("\n", " ")
    return c if len(c) <= n else c[:n] + "..."


class NoorCore:
    def __init__(self, store, provider, knowledge=None, documents=None, research_starter=None, doc_analyser=None):
        self.store, self.provider, self.knowledge, self.documents = store, provider, knowledge, documents
        mods = [NoorMath()]
        if knowledge:
            mods.append(MemoryModule(knowledge))
        if research_starter:
            mods.append(ResearchModule(research_starter))
        if documents and doc_analyser:
            mods.append(DocumentModule(documents, provider, *doc_analyser))
        dm = [m for m in domain_modules() if m.name not in {x.name for x in mods}]
        self.modules = {m.name: m for m in mods + dm}

    def classify(self, text: str):
        scored = [(m.score(text), m.name) for m in self.modules.values()]
        sel = [n for s, n in sorted(scored, key=lambda x: -x[0]) if s > 0]
        return sel or ["NOOR CORE"]

    @staticmethod
    def _k_line(h):
        return f"- K{h['id']} [{h['kind']}] {h['title']}: {_snippet(h['content'])}" + (f" (source: {h['source']})" if h["source"] else "")

    @staticmethod
    def _d_line(d):
        src = d["source_url"] or d["filename"]
        return f"- D{d['doc_id']}#{d['idx']} {d['filename']} [{d['evidence']}]: {_snippet(d['text'])} (source: {src})"

    def _local_answer(self, findings, hits, dhits, question=""):
        parts = [f["finding"] for f in findings if f.get("finding")]
        if hits or dhits:
            res = native_reader.answer(question, hits, dhits, getattr(self.knowledge, "embedder", None))
            if not res["abstained"]:
                parts.append(native_reader.format_answer(res))
            elif not parts:
                lines = [self._k_line(h) for h in hits[:2]] + [self._d_line(d) for d in dhits[:2]]
                parts.append("I could not find a sentence in your sources that clearly answers this. Closest excerpts:\n" + "\n".join(lines))
        return "\n\n".join(parts)

    def respond(self, conversation_id: int, text: str) -> dict:
        history = self.store.messages(conversation_id)
        self.store.add_message(conversation_id, "user", text)
        if not history:
            self.store.set_title(conversation_id, text.strip().replace("\n", " "))

        selected = self.classify(text)
        findings = []
        for name in selected:
            mod = self.modules.get(name)
            r = mod.handle(text, {"conversation_id": conversation_id}) if mod else None
            if r:
                findings.append(r)

        direct = next((f for f in findings if f.get("direct")), None)
        if direct:
            answer, source, used = direct["finding"], "module", [direct["module"]]
        else:
            hits = self.knowledge.search(text, limit=4) if self.knowledge else []
            dhits = self.documents.search(text, limit=4) if self.documents else []
            computed = [f for f in findings if f.get("finding")]
            prompts = [f for f in findings if f.get("prompt")]
            local = self._local_answer(computed, hits, dhits, text)
            used = [f["module"] for f in computed] + (["NOOR MEMORY"] if (hits or dhits) else [])
            if self.provider.available():
                used += [f["module"] for f in prompts]
                msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
                msgs += [{"role": "system", "content": f["prompt"]} for f in prompts]
                if hits:
                    ctx = "\n".join(f"[K{h['id']} | {h['kind']} | source: {h['source'] or 'none'}] {h['title']}: {_snippet(h['content'], 600)}" for h in hits)
                    msgs.append({"role": "system", "content":
                        "Retrieved from NOOR MEMORY. Use only if relevant and cite the K-number. Items labelled hypothesis, "
                        "speculation, interpretation or user_note are NOT established facts.\n" + ctx})
                if dhits:
                    ctx = "\n".join(f"[D{d['doc_id']}#{d['idx']} | {d['filename']} | evidence: {d['evidence']} | source: {d['source_url'] or 'uploaded file'}] {_snippet(d['text'], 700)}" for d in dhits)
                    msgs.append({"role": "system", "content":
                        "Excerpts from the user's document library. Use only if relevant, cite the D-reference, and respect the evidence level "
                        "(e.g. a preprint is not peer-reviewed).\n" + ctx})
                if computed:
                    msgs.append({"role": "system", "content": "Verified module results: " + "; ".join(f["finding"] for f in computed)})
                msgs += [{"role": m["role"], "content": m["content"]} for m in history[-20:]]
                msgs.append({"role": "user", "content": text})
                try:
                    answer, source = self.provider.generate(msgs), "model"
                    refs = [f"K{h['id']}" for h in hits] + [f"D{d['doc_id']}#{d['idx']}" for d in dhits]
                    if refs:
                        answer += "\n\n[Consulted: " + ", ".join(refs) + "]"
                except ModelError as e:
                    answer, source = f"(The model server failed: {e})\n\n" + (local or NO_MODEL_TEXT), "error"
            elif local:
                answer, source = local, "module"
            else:
                answer, source = NO_MODEL_TEXT, "no_model"
            used = used or selected[:1]

        label = ", ".join(dict.fromkeys(used))
        mid = self.store.add_message(conversation_id, "assistant", answer, label)
        self.store.log_event("chat", f"routed to {label} ({source})")
        return {"conversation_id": conversation_id, "message_id": mid, "answer": answer, "modules": selected,
                "used": list(dict.fromkeys(used)), "source": source}
