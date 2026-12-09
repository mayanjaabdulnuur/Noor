"""Domain modules (SCIENCE, PHILOSOPHY, TECHNOLOGY, LEARN).
HONEST NOTE: in Phase 2 these contribute a specialised instruction prompt to the connected language model.
They have no knowledge of their own and do nothing without a model."""

EPISTEMIC = ("Label claims as established fact, theory, hypothesis or speculation. "
             "If you are unsure, say so. Never invent sources.")


class DomainModule:
    needs_model = True

    def __init__(self, name, description, keywords, prompt):
        self.name, self.description, self.keywords, self.prompt = name, description, keywords, prompt + " " + EPISTEMIC

    def score(self, text: str) -> float:
        low = " " + text.lower() + " "
        return float(sum(1 for k in self.keywords if k in low))

    def handle(self, text, ctx=None):
        return {"module": self.name, "prompt": self.prompt}


def domain_modules():
    return [
        DomainModule("NOOR SCIENCE", "Science reasoning via the connected model (prompt-specialised)",
                     ("physics", "chemistry", "biology", "atom", "energy", "cell", "quantum", "universe", "gravity",
                      "molecule", "astronomy", "medicine", "species", "dna"),
                     "Act as a careful scientist. Explain mechanisms, state assumptions and the strength of the evidence."),
        DomainModule("NOOR PHILOSOPHY", "Philosophical analysis via the connected model (prompt-specialised)",
                     ("philosophy", "ethics", "consciousness", "meaning", "existence", "free will", "moral", "mind",
                      "truth", "logic"),
                     "Act as a rigorous philosopher. Present the main competing positions fairly and note which claims are interpretation."),
        DomainModule("NOOR TECHNOLOGY", "Technology and engineering help via the connected model (prompt-specialised)",
                     ("code", "python", "software", "program", "algorithm", "computer", "network", "neural", "database",
                      "engineering", "javascript", "termux"),
                     "Act as a senior engineer. Give correct, tested-style code and mention compatibility limits."),
        DomainModule("NOOR LEARN", "Step-by-step teaching via the connected model (prompt-specialised)",
                     ("learn", "teach", "explain", "lesson", "homework", "exam", "study", "quiz", "understand", "tutor"),
                     "Act as a patient tutor. Explain step by step, check understanding, and give a short practice question."),
    ]
