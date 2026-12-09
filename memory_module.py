"""NOOR MEMORY conversational interface: 'remember that ...' stores a user note."""
import re

REMEMBER = re.compile(r"^\s*(?:please\s+)?(?:remember|note down|note)\s+(?:that\s+)?[:,\-]?\s*(.+)$", re.I | re.S)


class MemoryModule:
    name = "NOOR MEMORY"
    description = "Stores and retrieves knowledge with epistemic labels, sources and links"

    def __init__(self, knowledge):
        self.knowledge = knowledge

    def score(self, text: str) -> float:
        return 5.0 if REMEMBER.match(text) else 0.0

    def handle(self, text, ctx=None):
        m = REMEMBER.match(text)
        if not m:
            return None
        cid = (ctx or {}).get("conversation_id", "?")
        iid = self.knowledge.add("", m.group(1), "user_note", f"user, conversation {cid}")
        return {"module": self.name, "direct": True,
                "finding": f"Saved to NOOR MEMORY as K{iid} (labelled user_note: your statement, not a verified fact)."}
