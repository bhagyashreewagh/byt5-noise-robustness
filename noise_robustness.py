#!/usr/bin/env python3
"""
Where does ByT5 actually break?

Systematic noise robustness comparison: ByT5-small vs T5-small.
ByT5 is claimed to be robust to character-level noise. But WHICH kinds?
And does it break earlier than T5 on certain noise types?

Noise types tested:
  A. char_sub      : random character substitution within words (preserves boundaries)
  B. boundary_del  : whitespace deletion — merges words ("hello world" -> "helloworld")
  C. char_insert   : random character insertion within words (shifts bytes, preserves boundaries)
  D. word_split    : splits words by inserting spaces ("hello" -> "hel lo")
  E. case_flip     : random case changes ("Hello" -> "hELLO")
  F. keyboard_typo : keyboard-proximity character substitution (realistic typos)
  G. char_delete   : random character deletion within words

Noise levels: 0, 1, 2, 5, 10, 20, 30, 50% of eligible positions

Metric:
  - Representation similarity: cosine sim of encoder hidden states (clean vs noisy)
    per layer — tells us WHERE in the network noise causes breakdown
  - Loss on span corruption task (T5's pretraining objective) — normalized degradation
  - Breakpoint: noise level at which similarity drops below 0.90

The surprising hypothesis:
  ByT5 is robust to A, C, E, F, G (within-word noise)
  BUT breaks EARLIER than T5 on B and D (boundary-disrupting noise)
  because ByT5's representations are implicitly organized around word boundaries.
"""

import torch
import torch.nn.functional as F
import numpy as np
import json, os, random, time, math, string, collections, urllib.request, zipfile, argparse
from transformers import T5ForConditionalGeneration, T5Tokenizer, AutoTokenizer

random.seed(42)
np.random.seed(42)

NOISE_LEVELS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
NOISE_TYPES  = ["char_sub", "boundary_del", "char_insert", "word_split",
                "case_flip", "keyboard_typo", "char_delete"]

# Keyboard proximity map for realistic typos
KEYBOARD_NEIGHBORS = {
    'a': 'sqwz', 'b': 'vghn', 'c': 'xdfv', 'd': 'srfce', 'e': 'wrsdf',
    'f': 'drtgv', 'g': 'ftyhb', 'h': 'gyujn', 'i': 'uojk', 'j': 'huikm',
    'k': 'jiol', 'l': 'kop', 'm': 'njk', 'n': 'bhjm', 'o': 'iklp',
    'p': 'ol', 'q': 'wa', 'r': 'edft', 's': 'awedxz', 't': 'rfgy',
    'u': 'yhji', 'v': 'cfgb', 'w': 'qase', 'x': 'zsdc', 'y': 'tghu',
    'z': 'asx',
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    default="./data")
    p.add_argument("--out_dir",     default="./noise_results")
    p.add_argument("--n_samples",   type=int, default=300,
                   help="Text chunks to evaluate per (noise_type, noise_level)")
    p.add_argument("--chunk_size",  type=int, default=256,
                   help="Characters per chunk")
    p.add_argument("--models",      default="byt5,t5",
                   help="Comma-separated: byt5, t5")
    return p.parse_args()

# ── Data ──────────────────────────────────────────────────────────────────────

def load_enwiki8(data_dir, n_chars=500_000):
    cache = os.path.join(data_dir, "enwiki8.npy")
    if os.path.exists(cache):
        return np.load(cache)[:n_chars]
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "enwiki8.zip")
    if not os.path.exists(zip_path):
        print("Downloading enwiki8...")
        urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik8.zip", zip_path)
    with zipfile.ZipFile(zip_path) as z:
        raw = z.read("enwik8")
    data = np.frombuffer(raw, dtype=np.uint8)
    np.save(cache, data)
    return data[:n_chars]

def get_clean_chunks(data, chunk_size, n_samples):
    """Sample n_samples clean ASCII text chunks."""
    chunks = []
    step = len(data) // n_samples
    for i in range(n_samples):
        start = i * step
        end   = start + chunk_size
        if end > len(data):
            break
        chunk = data[start:end]
        try:
            text = bytes(chunk.tolist()).decode('utf-8', errors='ignore')
            # Keep only printable ASCII for clean comparison
            text = ''.join(c for c in text if c.isprintable() or c in ' \n\t')
            if len(text) >= chunk_size // 2:
                chunks.append(text[:chunk_size])
        except Exception:
            pass
    return chunks[:n_samples]

# ── Noise functions ───────────────────────────────────────────────────────────

def apply_noise(text, noise_type, noise_level):
    if noise_level == 0.0:
        return text

    if noise_type == "char_sub":
        # Random character substitution within words
        chars = list(text)
        for i, c in enumerate(chars):
            if c.isalpha() and random.random() < noise_level:
                chars[i] = random.choice(string.ascii_lowercase)
        return ''.join(chars)

    elif noise_type == "boundary_del":
        # Delete spaces/punctuation — merges words
        chars = list(text)
        for i, c in enumerate(chars):
            if c == ' ' and random.random() < noise_level:
                chars[i] = ''
        return ''.join(chars)

    elif noise_type == "char_insert":
        # Insert random characters within words
        result = []
        for c in text:
            result.append(c)
            if c.isalpha() and random.random() < noise_level:
                result.append(random.choice(string.ascii_lowercase))
        return ''.join(result)

    elif noise_type == "word_split":
        # Split words by inserting spaces mid-word
        result = []
        in_word = False
        word_buf = []
        for c in text:
            if c.isalpha():
                word_buf.append(c)
                in_word = True
            else:
                if word_buf:
                    # Possibly split this word
                    word = word_buf
                    if len(word) > 2 and random.random() < noise_level:
                        split_pos = random.randint(1, len(word) - 1)
                        word = word[:split_pos] + [' '] + word[split_pos:]
                    result.extend(word)
                    word_buf = []
                result.append(c)
        if word_buf:
            result.extend(word_buf)
        return ''.join(result)

    elif noise_type == "case_flip":
        # Random case changes
        chars = list(text)
        for i, c in enumerate(chars):
            if c.isalpha() and random.random() < noise_level:
                chars[i] = c.upper() if c.islower() else c.lower()
        return ''.join(chars)

    elif noise_type == "keyboard_typo":
        # Keyboard proximity substitutions
        chars = list(text)
        for i, c in enumerate(chars):
            cl = c.lower()
            if cl in KEYBOARD_NEIGHBORS and random.random() < noise_level:
                neighbor = random.choice(KEYBOARD_NEIGHBORS[cl])
                chars[i] = neighbor.upper() if c.isupper() else neighbor
        return ''.join(chars)

    elif noise_type == "char_delete":
        # Delete random characters within words
        result = []
        for c in text:
            if c.isalpha() and random.random() < noise_level:
                pass  # skip = delete
            else:
                result.append(c)
        return ''.join(result)

    return text

# ── Model wrapper ─────────────────────────────────────────────────────────────

class ModelWrapper:
    def __init__(self, model_name, device):
        self.name = model_name
        self.device = device

        if model_name == "byt5":
            print("  Loading ByT5-small...")
            self.model = T5ForConditionalGeneration.from_pretrained(
                "google/byt5-small", use_safetensors=True
            ).to(device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained("google/byt5-small")
            self.is_byte_level = True
        else:
            print("  Loading T5-small...")
            self.model = T5ForConditionalGeneration.from_pretrained(
                "t5-small", use_safetensors=True
            ).to(device).eval()
            self.tokenizer = T5Tokenizer.from_pretrained("t5-small")
            self.is_byte_level = False

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"  Parameters: {n_params/1e6:.1f}M")

    def encode(self, texts, max_length=512):
        """Encode a batch of texts, return encoder hidden states."""
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(self.device)

        with torch.no_grad():
            out = self.model.encoder(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                output_hidden_states=True,
            )
        # out.hidden_states: tuple of (n_layers+1) tensors [B, T, D]
        return out.hidden_states, enc.attention_mask

    def compute_span_loss(self, clean_texts, noisy_texts, max_length=256):
        """
        T5-style span corruption: mask 15% of tokens in noisy input,
        compute loss of predicting clean targets.
        Normalized by clean baseline.
        """
        losses = []
        for clean, noisy in zip(clean_texts, noisy_texts):
            enc_noisy = self.tokenizer(
                noisy, return_tensors="pt", truncation=True, max_length=max_length
            ).to(self.device)
            enc_clean = self.tokenizer(
                clean, return_tensors="pt", truncation=True, max_length=max_length
            ).to(self.device)

            with torch.no_grad():
                out = self.model(
                    input_ids=enc_noisy.input_ids,
                    labels=enc_clean.input_ids,
                )
            losses.append(out.loss.item())
        return float(np.mean(losses))


# ── Similarity measurement ────────────────────────────────────────────────────

def mean_pool_hidden(hidden_states, attention_mask):
    """
    Pool hidden states using attention mask.
    hidden_states: [B, T, D]
    Returns: [B, D]
    """
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden_states * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

def compute_rep_similarity(clean_hidden, noisy_hidden, clean_mask, noisy_mask):
    """
    Compare encoder representations of clean vs noisy text.
    Returns per-layer cosine similarity.
    """
    n_layers = min(len(clean_hidden), len(noisy_hidden))
    sims = []
    for l in range(n_layers):
        # Mean-pool over sequence length
        c = mean_pool_hidden(clean_hidden[l], clean_mask)   # [B, D]
        n = mean_pool_hidden(noisy_hidden[l], noisy_mask)   # [B, D]
        c_norm = F.normalize(c, dim=-1)
        n_norm = F.normalize(n, dim=-1)
        sim = (c_norm * n_norm).sum(-1).mean().item()       # scalar
        sims.append(sim)
    return sims


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    print("Loading enwiki8...")
    data = load_enwiki8(args.data_dir)
    clean_chunks = get_clean_chunks(data, args.chunk_size, args.n_samples)
    print(f"Got {len(clean_chunks)} clean chunks")

    # Load models
    models_to_run = [m.strip() for m in args.models.split(",")]
    model_wrappers = {}
    for mname in models_to_run:
        print(f"\nLoading {mname}...")
        model_wrappers[mname] = ModelWrapper(mname, device)

    all_results = {}

    for mname, wrapper in model_wrappers.items():
        print(f"\n{'='*60}")
        print(f"Model: {mname.upper()}")
        print(f"{'='*60}")

        model_results = {}

        # Get clean baseline hidden states
        print("Computing clean baseline representations...")
        clean_hidden_all = []
        clean_mask_all   = []
        BATCH = 8
        for i in range(0, len(clean_chunks), BATCH):
            batch = clean_chunks[i:i+BATCH]
            h, m = wrapper.encode(batch)
            clean_hidden_all.append(([hh.cpu() for hh in h], m.cpu()))

        # Clean baseline loss
        print("Computing clean baseline loss...")
        clean_loss = wrapper.compute_span_loss(clean_chunks[:50], clean_chunks[:50])
        print(f"  Clean baseline loss: {clean_loss:.4f}")

        for noise_type in NOISE_TYPES:
            print(f"\n  Noise type: {noise_type}")
            type_results = {"levels": {}}

            for noise_level in NOISE_LEVELS:
                # Apply noise to all chunks
                noisy_chunks = [
                    apply_noise(c, noise_type, noise_level)
                    for c in clean_chunks
                ]

                # Compute representation similarity
                sim_per_layer_all = []
                for i in range(0, len(clean_chunks), BATCH):
                    batch_noisy = noisy_chunks[i:i+BATCH]
                    batch_clean_h, batch_clean_m = clean_hidden_all[i // BATCH]

                    noisy_h, noisy_m = wrapper.encode(batch_noisy)
                    noisy_h_cpu = [hh.cpu() for hh in noisy_h]
                    noisy_m_cpu = noisy_m.cpu()

                    sims = compute_rep_similarity(
                        batch_clean_h, noisy_h_cpu,
                        batch_clean_m, noisy_m_cpu
                    )
                    sim_per_layer_all.append(sims)

                # Average across batches
                mean_sims = np.array(sim_per_layer_all).mean(axis=0).tolist()

                # Compute span loss degradation (on subset for speed)
                noisy_loss = wrapper.compute_span_loss(
                    clean_chunks[:50], noisy_chunks[:50]
                )
                loss_degradation = (noisy_loss - clean_loss) / (abs(clean_loss) + 1e-9)

                type_results["levels"][noise_level] = {
                    "sim_per_layer": mean_sims,
                    "mean_sim_early": float(np.mean(mean_sims[:3])),
                    "mean_sim_late":  float(np.mean(mean_sims[-3:])),
                    "span_loss": noisy_loss,
                    "loss_degradation_pct": loss_degradation * 100,
                }

                # Find breakpoint (first layer where sim < 0.90)
                breakpoint_layer = None
                for l, s in enumerate(mean_sims):
                    if s < 0.90:
                        breakpoint_layer = l
                        break

                print(f"    noise={noise_level*100:5.1f}%  "
                      f"sim_early={mean_sims[0]:.4f}  "
                      f"sim_late={mean_sims[-1]:.4f}  "
                      f"loss_deg={loss_degradation*100:+.1f}%  "
                      f"break@layer={breakpoint_layer}")

            model_results[noise_type] = type_results

        all_results[mname] = model_results

    # ── Print summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY: Where does each model break? (sim < 0.90 in final layer)")
    print(f"{'='*60}")
    print(f"{'Noise Type':20s}", end="")
    for mname in models_to_run:
        print(f"  {mname:>12s}", end="")
    print()
    print("-" * (20 + 14 * len(models_to_run)))

    for noise_type in NOISE_TYPES:
        print(f"{noise_type:20s}", end="")
        for mname in models_to_run:
            breakpoint_level = "never"
            for level in NOISE_LEVELS:
                res = all_results[mname][noise_type]["levels"].get(level, {})
                sims = res.get("sim_per_layer", [])
                if sims and sims[-1] < 0.90:
                    breakpoint_level = f"{level*100:.0f}%"
                    break
            print(f"  {breakpoint_level:>12s}", end="")
        print()

    # ── Key finding: boundary vs within-word noise ─────────────────────────────
    print(f"\n{'='*60}")
    print("KEY FINDING: Boundary-disrupting vs within-word noise")
    print(f"{'='*60}")
    boundary_types  = ["boundary_del", "word_split"]
    intraword_types = ["char_sub", "char_insert", "case_flip", "keyboard_typo", "char_delete"]
    PROBE_LEVEL     = 0.10  # 10% noise

    for mname in models_to_run:
        print(f"\n  {mname.upper()}:")
        for nt in boundary_types + intraword_types:
            res = all_results[mname][nt]["levels"].get(PROBE_LEVEL, {})
            sim_late = res.get("mean_sim_late", float("nan"))
            deg      = res.get("loss_degradation_pct", float("nan"))
            tag = "BOUNDARY" if nt in boundary_types else "intra-word"
            print(f"    [{tag:9s}] {nt:20s}: sim={sim_late:.4f}  loss_deg={deg:+.1f}%")

    # ── Save ───────────────────────────────────────────────────────────────────
    out_path = os.path.join(args.out_dir, "noise_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFull results saved to {out_path}")
    print("DONE.")

if __name__ == "__main__":
    main()
