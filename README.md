# NOOR X

Independent AI research and learning platform. Built in phases. Runs locally (Termux/Android first).

## Status honesty
| Capability | Status |
|---|---|
| Chat, saved conversations, labelled knowledge memory, document library, research engine, autonomy, evaluation, backups | Working (Phases 1-4; Phases 1-4 confirmed running on a phone) |
| Read PDF, DOCX, XLSX, PPTX, ODT, EPUB, RTF, HTML, text | Working in tests |
| Read images and scanned PDFs (OCR) | Working in tests; needs `pkg install tesseract poppler` |
| Describe photos/diagrams | Needs a vision-capable model you connect (docs/MODELS.md) |
| Document analysis: key sentences, terms, structure, gaps (quoted from the document) | Working, no model needed |
| Written summaries, explanations, study questions | Need a connected language model |
| NOOR EVOLUTION: analyse own code, propose, sandbox-test, approve, deploy, snapshot, rollback | Working in tests |
| Self-tuning of settings against a fixed benchmark | Working in tests |
| Model-written code proposals | Implemented and tested with a scripted model; real small models often cannot produce usable patches |
| Model training pipeline: dataset prep, our own BPE tokenizer, n-gram baseline model, evaluation, checkpoints, versions | Working in tests |
| Neural (GPT) trainer | Written, **untested** (needs PyTorch on a PC/GPU server; very hard on Termux) |
| NOOR READER: our own answer-extraction algorithm (quotes the sentences that answer your question, says "not found" otherwise) | Working in tests; no model needed |
| NOOR SEM: our own word-meaning model trained from your text; turns on semantic search with no external model | Working in tests; quality grows with your library |
| Own trained chat LLM | Future goal. Not included. A chat-capable model needs billions of words and GPUs; ours (n-gram, NOOR SEM) cannot hold a conversation. |
| **Phase 6** Export/import of your whole NOOR X (verified bundle), tamper/zip-attack checks, `python migrate.py` | Working in tests |
| Remote access: owner/user tokens, sessions, lockout, HTTPS-or-refuse startup, security headers | Working in tests (middleware logic tested with a stand-in for FastAPI) |
| Off-device backup mirror (folder outside the app) | Working in tests |
| Hardware report + model-size recommendation | Working in tests |
| 👍/👎 on answers (with corrections) -> fine-tuning kit (data + LoRA script) | Data export working in tests; **the LoRA script is untested** (needs a GPU) |
| Register a model file made elsewhere (GGUF) as a versioned, hash-checked model | Working in tests |
| API key for remote model servers | Working in tests |
| Docker / Caddy / systemd deployment files | **Templates, never run** |
| Live arXiv/Crossref/Wikipedia calls | Worked against sample responses in tests; confirm on your phone |

"Understanding" a document in depth requires a language model. The biggest single upgrade for NOOR X is connecting one (docs/MODELS.md).

## Install and run (Termux)
    pkg update && pkg upgrade -y
    pkg install python git python-pydantic tesseract poppler -y
    cd ~/NOOR-X && pip install -r requirements.txt
    python check.py
    python -m unittest discover -s tests
    python main.py
Open http://127.0.0.1:8000. If `pkg install tesseract poppler` reports an unknown package, tell me.

## What "our own model" means today (no outside model needed)
- **NOOR READER** answers questions by quoting the best-matching sentences from your documents and knowledge, with references, evidence labels and a confidence. It declines when your sources do not answer. It cannot reason, combine facts or paraphrase.
- **NOOR SEM** (Owner Dashboard -> Own model training -> *Train NOOR SEM*) learns which words mean similar things from YOUR text, so searching "car" can find "automobile". It only knows what your documents contain, so train it again after adding more.
- **N-gram baseline** exercises the training pipeline and sets a score for future neural models. It cannot chat.
- A smart chat model is still a separate piece: an open-weights model you host (docs/MODELS.md). The path to making it truly "ours" is Phase 6: fine-tune an open model on a GPU with data exported from NOOR X, then load it back.

## Phase 6: moving to a server, more compute, a model that is yours
- **Owner Dashboard -> Compute and hardware**: what this device can run (real memory/CPU/disk numbers) and a rule-of-thumb model size.
- **Migration and backups**: *Export everything now* makes one verified file (database, documents, trained models, reports; never passwords/tokens or `local.json`). Restore on a new install with NOOR X stopped: `python migrate.py import FILE.zip` (`--replace` saves the current install first). Verify any bundle with `python migrate.py verify FILE.zip`. Set `backup.mirror_dir` in `configuration/local.json` to a folder outside the app (for example `~/storage/shared/NOOR-backups`) so backups survive an app reset.
- **Remote/cloud use**: see `deploy/README-DEPLOY.md`. NOOR X refuses to listen on a network without an owner token (`python main.py --set-token owner`) and HTTPS. Local phone use is unchanged: no sign-in.
- **A model that is yours**: rate answers 👍/👎 (type the right answer when you mark 👎). *Build fine-tuning kit* packages those, your knowledge and your documents with a training script. Follow `cloud/finetune/README_FINETUNE.md` on a GPU you control, then *Register a model file made elsewhere*. It is still built on an open base model, so that model's licence applies.

## Documents (Library page)
Upload any supported file. Tap a document to read it and see its analysis. The line under the upload box shows what this install can read (PDF text, image OCR, scanned-PDF OCR, vision, language model). In chat: `summarise D3`, `explain D3`, `quiz me on D3`.

## NOOR EVOLUTION (Owner Dashboard -> Evolution)
1. **Analyse my code** finds long/complex functions, risky patterns, low evaluation scores.
2. **Propose a change** (paste JSON; or ask a connected model to draft a fix for a finding).
3. Every proposal goes through gates in a sandbox copy: validate -> compile -> security scan -> benchmark (must not get worse) -> full unit tests.
4. Passing proposals wait for **your approval**. Deploy makes a verified recovery snapshot first, applies the change, runs compile/import checks, and rolls back automatically on failure. Restart NOOR X to load deployed code.
5. **Rollback** to any snapshot at any time. **Self-tuned settings** (retrieval strictness, link threshold) are adjusted only if the benchmark improves; each change is logged and resettable.

What it can NEVER change itself ("frozen"): `security/`, `configuration/`, existing tests, its own gates and rollback code (`intelligence/evolution/`), the internet gateway, the database schema, backups, entry points. Auto-deploy is off (`evolution.auto_deploy` in settings).
Limits, honestly: the static security scan is a heuristic, not a proof; on Termux the sandbox cannot block network access at OS level (it blocks it by code policy and by never running unreviewed code outside the sandbox); the benchmark is small, so green means "did not get worse on these checks", not "better in general".

## Model training (Owner Dashboard -> Own model training)
Builds a dataset from your library and knowledge (excludes research abstracts, hypotheses and speculation by default; drops paragraphs that look like secrets), trains our own BPE tokenizer and an n-gram baseline, evaluates in bits per byte, saves a hash-verified versioned checkpoint, and lets you compare versions and sample text. You need roughly 3,000+ characters first. You must have the right to train on the sources you include.

## Autonomy, backups, Android limits, security
As before: autonomy is OFF until you enable it; backups and snapshots always run; Android may freeze Termux (use `termux-wake-lock`, keep the app open); everything is resumable from SQLite. Binds to 127.0.0.1 only; no login, so never expose the port. Internet access only through `research/sources/fetcher.py` (approved hosts in `configuration/sources.json`).

## Version control
    git init && git add . && git commit -m "NOOR X phase 6"
