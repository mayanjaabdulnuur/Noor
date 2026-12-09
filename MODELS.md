# Connecting a language model (Phase 2)

NOOR X talks to any local server that speaks the OpenAI-style API. Nothing is sent to commercial services.

## Step 1: get a server
In Termux try:  `pkg install llama-cpp`   (provides `llama-server`).
If that package is not available on your device, tell me and we will use another route
(build llama.cpp, or run the model on a PC/another phone on your Wi-Fi and point `base_url` at it).

## Step 2: get a small model (GGUF format)
A phone needs a small model (roughly 0.5B-3B parameters, 4-bit quantised, 1-3 GB).
Candidates to look at on Hugging Face: Qwen2.5 Instruct small sizes, SmolLM2 Instruct, Phi-3.5-mini Instruct.
LICENCES: I could not verify licences from my build environment, and they differ per model and per size.
Read each model card before depending on it. NOOR X's requirement is that the licence allows your intended use.

## Step 3: run it
    sh scripts/start_model.sh ~/models/your-model.gguf
Leave that Termux session open, open a second session for NOOR X.

## Step 4: tell NOOR X
Create `configuration/local.json` (your private overrides, ignored by git):
    {"model": {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1", "model_name": "local-model"}}
Restart `python main.py`. The top bar shows "Model connected".

## Optional: semantic search
Semantic search needs an embedding model served on a second port (e.g. 8081, started with `--embeddings`).
Chat models usually make poor embeddings, so a small dedicated embedding model is better. Then add to local.json:
    "embedding": {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8081/v1", "model_name": "embed"}
Existing items: POST /api/knowledge/reindex (or restart and add new items; I can add a button in Phase 3).
Without it, search is keyword-based (SQLite FTS5 BM25), which is real but not semantic.

## Photos and diagrams (NOOR VISION)
Reading TEXT in images and scanned PDFs needs only OCR (`pkg install tesseract poppler`), no model.
Describing what a photo or diagram SHOWS needs a vision-capable model served with an OpenAI-style API
(for llama.cpp this means a multimodal model plus its projector file, started with `--mmproj`; check the model card).
Then add to configuration/local.json:
    "vision": {"enabled": true}
Descriptions are labelled "written by an AI model; may contain errors" inside the stored text.

## Why a language model matters for documents
Without a model NOOR X can read, search and give EXTRACTIVE analysis (quoted key sentences, terms, structure).
Written summaries, explanations, study questions and answers that combine several passages need a connected model.
