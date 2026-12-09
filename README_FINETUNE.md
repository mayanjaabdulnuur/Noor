# Making a model that is yours (fine-tuning kit)

What this is: you take an open-weights chat model (the "base") and teach it from YOUR NOOR X data (LoRA fine-tuning). The result is
a model file that you own and run yourself. It is still built on the base model, so the BASE MODEL'S LICENCE applies. Read it.

## What is in this kit
- `chat.jsonl`: answers you rated 👍 and answers you corrected (these are the most valuable examples).
- `knowledge.jsonl`: your recorded knowledge, with labels kept (hypothesis/speculation are stated as such, so the model learns not to treat them as fact).
- `corpus.jsonl`: paragraphs from your documents (research abstracts excluded unless you included them; secrets filtered).
- `rejected.jsonl`: answers you marked 👎 (for future preference training).
- `train_lora.py`: the training script (UNTESTED by the NOOR X developer environment; expect to adjust it).

## Honest expectations
A few dozen examples will not change a model much. Hundreds of approved/corrected answers will. Fine-tuning on documents teaches style and
familiarity more than reliable facts, so keep NOOR READER and the Library for accurate recall.

## Steps
1. Get a GPU: your own PC, Google Colab, or a rented cloud GPU. 16 GB of GPU memory is enough for a 1.5B model.
2. Upload this zip ONLY to a machine you control (it contains private data). Unzip it.
3. `pip install torch transformers peft`
4. `python train_lora.py --base Qwen/Qwen2.5-1.5B-Instruct --chat chat.jsonl --knowledge knowledge.jsonl --corpus corpus.jsonl --out out`
   (any chat model you are allowed to use works; check its licence).
5. Convert and shrink it for the phone (see the commands the script prints at the end; check the current llama.cpp docs).
6. Copy the `.gguf` file to your phone, e.g. `~/models/noor-ft-q4_k_m.gguf`.
7. In NOOR X: Owner Dashboard -> Own model training -> Register external model (give the full path). It becomes a versioned, hash-verified model.
8. Start it with `sh scripts/start_model.sh ~/models/noor-ft-q4_k_m.gguf`, then Owner Dashboard -> Run evaluation. Compare its `model_qa` score with the previous model: NOOR X records scores per model and warns about regressions.
