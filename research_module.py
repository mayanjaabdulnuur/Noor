"""NOOR RESEARCH conversational entry: 'research: <question>' queues a research project."""
import re

PATTERN = re.compile(r"^\s*(?:please\s+)?(?:research|investigate)\s*(?::|on\b|into\b|about\b)\s*(.+)$", re.I | re.S)


class ResearchModule:
    name = "NOOR RESEARCH"
    description = "Queues controlled research projects on approved sources"

    def __init__(self, starter):
        self.starter = starter      # callable(question) -> project id

    def score(self, text):
        return 5.0 if PATTERN.match(text) else 0.0

    def handle(self, text, ctx=None):
        m = PATTERN.match(text)
        if not m:
            return None
        try:
            pid = self.starter(m.group(1).strip())
        except ValueError as e:
            return {"module": self.name, "direct": True, "finding": f"Could not start research: {e}"}
        return {"module": self.name, "direct": True,
                "finding": f"Research project P{pid} queued. It searches the approved sources, stores what it finds, and writes a report "
                           f"(see the Research page). It needs internet access and NOOR X to stay open."}
