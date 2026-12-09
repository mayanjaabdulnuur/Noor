"""NOOR LEARN document entry: 'summarise D3', 'analyse D3', 'explain D3', 'quiz me on D3'."""
import re

PATTERN = re.compile(r"^\s*(?:please\s+)?(summari[sz]e|summary of|analy[sz]e|explain|quiz me on|questions? (?:from|about|on))\s+"
                     r"(?:the\s+)?(?:document\s+)?D(\d+)\b", re.I)
MODE = {"explain": "explain", "quiz": "questions", "question": "questions"}


class DocumentModule:
    name = "NOOR LEARN"
    description = "Document analysis"

    def __init__(self, docs, provider, analyser, queue_model):
        self.docs, self.provider, self.analyser, self.queue_model = docs, provider, analyser, queue_model

    def score(self, text):
        return 5.0 if PATTERN.match(text) else 0.0

    def handle(self, text, ctx=None):
        m = PATTERN.match(text)
        if not m:
            return None
        verb, did = m.group(1).lower(), int(m.group(2))
        doc = self.docs.get(did)
        if not doc:
            return {"module": self.name, "direct": True, "finding": f"There is no document D{did} in your library."}
        mode = next((v for k, v in MODE.items() if verb.startswith(k)), "summary")
        full = self.docs.text(did, 0, 10**9)["text"]
        out = self.analyser.format_extractive(self.analyser.extractive_analysis(full), doc["filename"])
        if self.provider.available():
            aid = self.queue_model(did, mode)
            out += (f"\n\nA model-written {mode} has been queued (analysis A{aid}). Open Library -> D{did} -> Analysis to read it when it finishes "
                    f"(slow on a phone).")
        elif mode == "questions":
            out = "Writing study questions needs a language model, which is not connected. Here is the extractive analysis to study from:\n\n" + out
        else:
            out += "\n\n(For a written summary or explanation, connect a language model.)"
        return {"module": self.name, "direct": True, "finding": out}
