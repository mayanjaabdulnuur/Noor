"""LoRA fine-tuning of an open-weights chat model on your NOOR X data. Run this on a PC or cloud GPU, NOT on the phone.

STATUS: UNTESTED. It was written without access to a GPU, PyTorch, transformers or peft, so expect to adjust it to your versions.
Install:  pip install torch transformers peft
Run:      python train_lora.py --base Qwen/Qwen2.5-1.5B-Instruct --chat chat.jsonl --knowledge knowledge.jsonl --corpus corpus.jsonl --out out
Check the base model's licence allows your use, and that you have the right to train on your data."""
import argparse
import json
import random


def rows(path):
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Hugging Face model id or a local folder")
    ap.add_argument("--chat"); ap.add_argument("--knowledge"); ap.add_argument("--corpus")
    ap.add_argument("--out", default="out"); ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2); ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments)

    random.seed(a.seed); torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = [tok.apply_chat_template(r["messages"], tokenize=False) for r in rows(a.chat) + rows(a.knowledge)]
    texts += [r["text"] for r in rows(a.corpus)]
    if len(texts) < 20:
        raise SystemExit("Too little data to fine-tune meaningfully (need at least a few dozen examples).")
    random.shuffle(texts)
    cut = max(1, int(len(texts) * 0.05)); val, train = texts[:cut], texts[cut:]

    class DS(torch.utils.data.Dataset):
        def __init__(self, items): self.items = items
        def __len__(self): return len(self.items)
        def __getitem__(self, i):
            return tok(self.items[i], truncation=True, max_length=a.max_len)

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16 if bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32))
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir=f"{a.out}/trainer", num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=a.batch,
                             gradient_accumulation_steps=a.grad_accum, logging_steps=10, save_strategy="no", bf16=bf16,
                             fp16=torch.cuda.is_available() and not bf16, report_to=[], seed=a.seed)
    trainer = Trainer(model=model, args=args, train_dataset=DS(train), eval_dataset=DS(val), data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    trainer.train()
    print("validation:", trainer.evaluate())
    model.save_pretrained(f"{a.out}/lora")
    merged = model.merge_and_unload()
    merged.save_pretrained(f"{a.out}/merged"); tok.save_pretrained(f"{a.out}/merged")
    print(f"\nDone. Merged model: {a.out}/merged\nNext, convert for the phone/llama.cpp (check the llama.cpp docs; names change between versions):\n"
          f"  python llama.cpp/convert_hf_to_gguf.py {a.out}/merged --outfile noor-ft-f16.gguf\n"
          f"  llama.cpp/llama-quantize noor-ft-f16.gguf noor-ft-q4_k_m.gguf Q4_K_M")


if __name__ == "__main__":
    main()
