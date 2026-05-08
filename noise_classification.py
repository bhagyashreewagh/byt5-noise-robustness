#!/usr/bin/env python3
"""
Where does ByT5 actually beat T5 — and where does it break first?

Experiment design (directly aligned with Prof. Sewoong's feedback):
  1. Fine-tune T5-small AND ByT5-small on clean SST-2 sentiment classification
  2. Evaluate BOTH on clean test set  → reveals if ByT5 is simply undertrained
  3. Evaluate BOTH on noisy test set  → reveals where byte-level wins / loses
  4. 7 noise types × 8 noise levels  → maps the full failure landscape

Theory (why ByT5 should win on noise):
  T5's tokenizer splits misspelled words into subword fragments or <unk>.
  "grreat" → ["gr", "##reat"] → loses "great" signal entirely.
  ByT5 sees every byte regardless — "grreat" is still close to "great" in byte space.

Theory (why ByT5 might LOSE on boundary noise):
  ByT5's representations are organized around word boundaries (spaces/punct).
  Deleting spaces merges words → destroys the implicit word-level structure ByT5 learned.
  T5's tokenizer is subword-based and may be more robust to missing spaces.

Key metric: Accuracy vs noise level curve. Crossover point = the finding.
"""

import torch
import torch.nn.functional as F
import numpy as np
import json, os, random, time, string, argparse
from torch.utils.data import DataLoader, Dataset
from transformers import (
    T5ForConditionalGeneration, T5Tokenizer,
    AutoTokenizer, get_linear_schedule_with_warmup
)
from datasets import load_dataset

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

NOISE_LEVELS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
NOISE_TYPES  = ["clean", "char_sub", "keyboard_typo", "char_delete",
                "case_flip", "boundary_del", "word_split"]

KEYBOARD_NEIGHBORS = {
    'a':'sqwz','b':'vghn','c':'xdfv','d':'srfce','e':'wrsdf',
    'f':'drtgv','g':'ftyhb','h':'gyujn','i':'uojk','j':'huikm',
    'k':'jiol','l':'kop','m':'njk','n':'bhjm','o':'iklp',
    'p':'ol','q':'wa','r':'edft','s':'awedxz','t':'rfgy',
    'u':'yhji','v':'cfgb','w':'qase','x':'zsdc','y':'tghu','z':'asx',
}

# ── Args ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir",        default="./task_results")
    p.add_argument("--models",         default="byt5,t5")
    p.add_argument("--train_steps",    type=int, default=2000)
    p.add_argument("--batch_size",     type=int, default=16)
    p.add_argument("--lr",             type=float, default=3e-4)
    p.add_argument("--max_input_len",  type=int, default=256)
    p.add_argument("--eval_samples",   type=int, default=500,
                   help="Number of validation examples per noise config")
    return p.parse_args()

# ── Noise ─────────────────────────────────────────────────────────────────────

def apply_noise(text, noise_type, noise_level):
    if noise_type == "clean" or noise_level == 0.0:
        return text
    chars = list(text)

    if noise_type == "char_sub":
        for i,c in enumerate(chars):
            if c.isalpha() and random.random() < noise_level:
                chars[i] = random.choice(string.ascii_lowercase)

    elif noise_type == "keyboard_typo":
        for i,c in enumerate(chars):
            cl = c.lower()
            if cl in KEYBOARD_NEIGHBORS and random.random() < noise_level:
                nb = random.choice(KEYBOARD_NEIGHBORS[cl])
                chars[i] = nb.upper() if c.isupper() else nb

    elif noise_type == "char_delete":
        chars = [c for c in chars
                 if not (c.isalpha() and random.random() < noise_level)]

    elif noise_type == "case_flip":
        for i,c in enumerate(chars):
            if c.isalpha() and random.random() < noise_level:
                chars[i] = c.upper() if c.islower() else c.lower()

    elif noise_type == "boundary_del":
        # Delete spaces — merges words (boundary-disrupting)
        chars = [c for c in chars
                 if not (c == ' ' and random.random() < noise_level)]

    elif noise_type == "word_split":
        # Insert spaces inside words (boundary-disrupting)
        result = []
        for c in chars:
            result.append(c)
            if c.isalpha() and random.random() < noise_level:
                result.append(' ')
        chars = result

    return ''.join(chars)

# ── Dataset ───────────────────────────────────────────────────────────────────

class SST2Dataset(Dataset):
    """SST-2 with optional noise injection."""
    LABEL_MAP = {0: "negative", 1: "positive"}

    def __init__(self, examples, tokenizer, max_len,
                 noise_type="clean", noise_level=0.0):
        self.examples   = examples
        self.tokenizer  = tokenizer
        self.max_len    = max_len
        self.noise_type = noise_type
        self.noise_level= noise_level

    def __len__(self): return len(self.examples)

    def __getitem__(self, idx):
        ex    = self.examples[idx]
        text  = apply_noise(ex["sentence"], self.noise_type, self.noise_level)
        label = self.LABEL_MAP[ex["label"]]
        # T5-style: "sst2 sentence: <text>"
        inp   = f"sst2 sentence: {text}"
        enc   = self.tokenizer(inp, max_length=self.max_len,
                               padding="max_length", truncation=True,
                               return_tensors="pt")
        tgt   = self.tokenizer(label, max_length=16,
                               padding="max_length", truncation=True,
                               return_tensors="pt")
        labels = tgt.input_ids.squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids":      enc.input_ids.squeeze(),
            "attention_mask": enc.attention_mask.squeeze(),
            "labels":         labels,
            "true_label":     ex["label"],
        }

# ── Training ──────────────────────────────────────────────────────────────────

def train_model(model, tokenizer, train_examples, args, device):
    dataset = SST2Dataset(train_examples, tokenizer, args.max_input_len)
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    opt     = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched   = get_linear_schedule_with_warmup(
        opt,
        num_warmup_steps=args.train_steps // 10,
        num_training_steps=args.train_steps
    )

    model.train()
    step, total_loss = 0, 0.0
    t0 = time.time()

    while step < args.train_steps:
        for batch in loader:
            if step >= args.train_steps:
                break
            out = model(
                input_ids      = batch["input_ids"].to(device),
                attention_mask = batch["attention_mask"].to(device),
                labels         = batch["labels"].to(device),
            )
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total_loss += loss.item()
            step += 1

            if step % 200 == 0:
                elapsed = time.time() - t0
                print(f"    step {step}/{args.train_steps}  "
                      f"loss={total_loss/step:.4f}  "
                      f"elapsed={elapsed:.0f}s")

    print(f"  Training done. Final loss: {total_loss/step:.4f}")

# ── Evaluation ────────────────────────────────────────────────────────────────

POSITIVE_WORDS = {"positive", "▁positive", "Ġpositive"}
NEGATIVE_WORDS = {"negative", "▁negative", "Ġnegative"}

def evaluate(model, tokenizer, examples, args, device,
             noise_type="clean", noise_level=0.0, debug=False):
    """Returns accuracy on examples under given noise."""
    dataset = SST2Dataset(examples[:args.eval_samples], tokenizer,
                          args.max_input_len, noise_type, noise_level)
    loader  = DataLoader(dataset, batch_size=32, shuffle=False)

    model.eval()
    correct, total = 0, 0
    abstain_count  = 0

    # One-time tokenizer diagnostic
    if debug:
        pos_tok = tokenizer("positive", add_special_tokens=False).input_ids
        neg_tok = tokenizer("negative", add_special_tokens=False).input_ids
        print(f"    [DIAG] tokenizer type: {type(tokenizer).__name__}")
        print(f"    [DIAG] 'positive' token_ids: {pos_tok}")
        print(f"    [DIAG] 'negative' token_ids: {neg_tok}")
        print(f"    [DIAG] pad_id={tokenizer.pad_token_id} eos_id={tokenizer.eos_token_id}")
        # Decode them back to verify round-trip
        rt_pos = tokenizer.decode(pos_tok)
        rt_neg = tokenizer.decode(neg_tok)
        print(f"    [DIAG] round-trip: '{rt_pos}' / '{rt_neg}'")

    n_debug = 0
    with torch.no_grad():
        for batch in loader:
            # Generate tokens — ByT5 needs more tokens (1 byte per token)
            # "positive"=8 bytes, "negative"=8 bytes, pad to 20 to be safe
            out = model.generate(
                input_ids      = batch["input_ids"].to(device),
                attention_mask = batch["attention_mask"].to(device),
                max_new_tokens = 20,
                do_sample      = False,
            )
            # Decode predictions
            for pred_ids, true_label in zip(out, batch["true_label"]):
                pred_text = tokenizer.decode(pred_ids, skip_special_tokens=True).strip().lower()
                # Debug: print first 8 predictions
                if debug and n_debug < 8:
                    print(f"    [DEBUG#{n_debug}] raw_ids={pred_ids[:15].tolist()}")
                    print(f"    [DEBUG#{n_debug}] decoded='{pred_text[:60]}' true={true_label.item()}")
                    n_debug += 1

                if "positive" in pred_text:
                    pred = 1
                elif "negative" in pred_text:
                    pred = 0
                else:
                    pred = -1  # abstain
                    abstain_count += 1

                if pred == true_label.item():
                    correct += 1
                total += 1

    if debug:
        print(f"    [DIAG] total={total} correct={correct} abstain={abstain_count}")
    return correct / total if total > 0 else 0.0

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load SST-2
    print("Loading SST-2...")
    sst2       = load_dataset("glue", "sst2")
    train_data = [ex for ex in sst2["train"]]
    val_data   = [ex for ex in sst2["validation"]]
    print(f"  Train: {len(train_data):,}  Val: {len(val_data):,}")

    models_to_run = [m.strip() for m in args.models.split(",")]
    all_results   = {}

    for mname in models_to_run:
        print(f"\n{'='*60}")
        print(f"MODEL: {mname.upper()}")
        print(f"{'='*60}")

        # Load model + tokenizer
        if mname == "byt5":
            model = T5ForConditionalGeneration.from_pretrained(
                "google/byt5-small", use_safetensors=True).to(device)
            tokenizer = AutoTokenizer.from_pretrained("google/byt5-small")
        else:
            model = T5ForConditionalGeneration.from_pretrained(
                "t5-small", use_safetensors=True).to(device)
            tokenizer = T5Tokenizer.from_pretrained("t5-small")

        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Params: {n_params/1e6:.1f}M")

        # Load saved checkpoint if exists, otherwise fine-tune
        ckpt_path = os.path.join(args.out_dir, f"{mname}_finetuned")
        if os.path.exists(ckpt_path):
            print(f"  Loading saved checkpoint from {ckpt_path}...")
            model = T5ForConditionalGeneration.from_pretrained(ckpt_path).to(device)
        else:
            print(f"  Fine-tuning for {args.train_steps} steps...")
            train_model(model, tokenizer, train_data, args, device)
            model.save_pretrained(ckpt_path)
            print(f"  Saved to {ckpt_path}")

        # Evaluate: clean baseline first
        print("  Evaluating on CLEAN test set...")
        clean_acc = evaluate(model, tokenizer, val_data, args, device,
                             noise_type="clean", noise_level=0.0, debug=True)
        print(f"  *** CLEAN ACCURACY: {clean_acc*100:.2f}% ***")
        print(f"  (If this is near 50%, model is undertrained — prof's concern confirmed)")

        model_results = {
            "clean_accuracy": clean_acc,
            "noise_curves":   {}
        }

        # Evaluate under all noise types and levels
        for noise_type in NOISE_TYPES[1:]:  # skip "clean", already done
            print(f"\n  Noise: {noise_type}")
            curve = {}

            for noise_level in NOISE_LEVELS:
                acc = evaluate(model, tokenizer, val_data, args, device,
                               noise_type, noise_level)
                drop = (clean_acc - acc) / (clean_acc + 1e-9) * 100
                curve[noise_level] = {
                    "accuracy":    acc,
                    "acc_pct":     acc * 100,
                    "drop_pct":    drop,
                }
                print(f"    noise={noise_level*100:5.1f}%  "
                      f"acc={acc*100:.1f}%  "
                      f"drop={drop:+.1f}%")

            model_results["noise_curves"][noise_type] = curve

        all_results[mname] = model_results
        del model
        torch.cuda.empty_cache()

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")

    # Clean accuracy comparison
    print("\nClean accuracy (is ByT5 undertrained?):")
    for mname in models_to_run:
        acc = all_results[mname]["clean_accuracy"]
        status = "OK" if acc > 0.80 else "LIKELY UNDERTRAINED" if acc > 0.60 else "UNDERTRAINED"
        print(f"  {mname:8s}: {acc*100:.2f}%  [{status}]")

    # Breakpoint table: noise level at which accuracy drops >20% from clean
    print("\nBreakpoint (noise level for >20% accuracy drop):")
    print(f"{'Noise Type':20s}", end="")
    for mname in models_to_run:
        print(f"  {mname:>10s}", end="")
    print()
    print("-" * (20 + 12 * len(models_to_run)))

    for noise_type in NOISE_TYPES[1:]:
        print(f"{noise_type:20s}", end="")
        for mname in models_to_run:
            bp = "never"
            clean = all_results[mname]["clean_accuracy"]
            curve = all_results[mname]["noise_curves"].get(noise_type, {})
            for level in NOISE_LEVELS:
                entry = curve.get(level, {})
                acc   = entry.get("accuracy", 1.0)
                if clean > 0 and (clean - acc) / clean > 0.20:
                    bp = f"{level*100:.0f}%"
                    break
            print(f"  {bp:>10s}", end="")
        print()

    # The KEY finding: boundary noise vs intra-word noise comparison
    print(f"\n{'='*60}")
    print("KEY FINDING: At 10% noise level")
    print(f"{'='*60}")
    PROBE = 0.10
    boundary_types  = ["boundary_del", "word_split"]
    intraword_types = ["char_sub", "keyboard_typo", "char_delete", "case_flip"]

    for mname in models_to_run:
        clean = all_results[mname]["clean_accuracy"]
        print(f"\n  {mname.upper()} (clean={clean*100:.1f}%):")
        print(f"  {'Type':12s}  {'Noise':20s}  {'Acc':>8s}  {'Drop':>8s}")
        for nt in boundary_types + intraword_types:
            tag = "[BOUNDARY]" if nt in boundary_types else "[intraword]"
            curve = all_results[mname]["noise_curves"].get(nt, {})
            entry = curve.get(PROBE, {})
            acc  = entry.get("acc_pct", float('nan'))
            drop = entry.get("drop_pct", float('nan'))
            print(f"  {tag:12s}  {nt:20s}  {acc:7.1f}%  {drop:+7.1f}%")

    # Save
    out_path = os.path.join(args.out_dir, "task_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_path}")
    print("DONE.")

if __name__ == "__main__":
    main()
