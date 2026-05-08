# Does ByT5 Actually Handle Noise Better? A Systematic Comparison

My advisor (Prof. Sewoong Oh, UW) pushed me to test a simple question with actual numbers rather than just theory: does ByT5, which reads raw bytes instead of word chunks, hold up better when text gets noisy?

The intuition is reasonable. T5 breaks words into subword tokens, so a typo like "grreat" might produce garbage tokens or `<unk>`. ByT5 sees every byte regardless, so in theory it should be more resilient. But nobody had mapped out *which* noise types it handles better and *where* inside the network things start breaking.

## What I Tested

Two models:
- **T5-small** (60.5M params), standard subword tokenizer
- **ByT5-small** (299.6M params), processes raw UTF-8 bytes, no tokenizer

Seven noise types at eight levels (0% to 50%):

| Type | What it does |
|---|---|
| `char_sub` | randomly replaces letters with other letters |
| `keyboard_typo` | replaces keys with physically adjacent keys |
| `char_delete` | randomly deletes letters |
| `char_insert` | randomly inserts letters inside words |
| `case_flip` | randomly flips letter case |
| `boundary_del` | deletes spaces, merging words together |
| `word_split` | inserts spaces inside words, splitting them |

Two measurements:
1. **Representation similarity**: cosine similarity between clean and noisy encoder hidden states, measured per layer (so I can see where in the network noise causes damage)
2. **Task accuracy**: both models fine-tuned on SST-2 sentiment classification, then evaluated under noise

## Results

### Representation Similarity (pretrained encoder, no fine-tuning)

At 20% noise, mean similarity in the last few layers:

| Noise Type | ByT5 | T5 |
|---|---|---|
| `char_sub` | 0.919 | 0.863 |
| `keyboard_typo` | 0.917 | 0.861 |
| `char_insert` | 0.913 | 0.860 |
| `case_flip` | 0.931 | 0.871 |
| `boundary_del` | **0.988** | **0.984** |
| `word_split` | **0.980** | **0.964** |

ByT5's representations are significantly more stable than T5's under character-level noise. But both models react almost the same to boundary noise (deleting/inserting spaces). That last part was surprising to me. I expected boundary noise to hurt ByT5 much more since it relies on spaces to implicitly detect word structure.

### Task Accuracy (T5 fine-tuned on SST-2)

T5 hits **91% clean accuracy** and degrades like this at 10% noise:

| Noise Type | Accuracy | Drop |
|---|---|---|
| `boundary_del` | 89.6% | -1.5% |
| `case_flip` | 83.8% | -7.9% |
| `char_delete` | 77.2% | -15.2% |
| `char_sub` | 74.8% | -17.8% |
| `keyboard_typo` | 74.8% | -17.8% |
| `word_split` | 81.8% | -10.1% |

T5 is weirdly robust to deleted spaces (1.5% drop even at 10% noise) but falls apart on character substitutions. The tokenizer seems to absorb boundary noise implicitly.

### ByT5 Task Accuracy: Mode Collapse

ByT5 completely failed to learn the classification task at 2000 training steps, the same budget T5 used to hit 91%. It mode-collapsed to always predicting "positive" regardless of input, giving 53% accuracy (which is just the base rate of positive examples in SST-2).

I ran into two bugs along the way that made debugging harder:

1. `max_new_tokens=5` was too short. ByT5 generates one byte per token, so "positive" needs 8 tokens. The model was generating "posit" which never matched the string check, giving 0% accuracy instead of the real result.
2. `max_length=8` in the label tokenization was too tight. "positive" is 8 bytes + EOS = 9 tokens, so with truncation the model learned to output "positiv" (7 bytes) and then EOS, again failing the string match.

After fixing both bugs, ByT5 still collapsed at 53%. The issue is genuine: ByT5 is 5x larger than T5 (299.6M vs 60.5M params) and processes roughly 4x more tokens per sentence (bytes vs subwords). At 2000 steps it simply hasn't seen enough signal to learn the distinction between positive and negative sentiment. My advisor raised this concern upfront ("might not be trained long enough") and the numbers confirm it.

Both bug fixes are in the current `noise_classification.py`. The relevant parameters if you want to reproduce or push further:

```python
# label tokenization -- needs to be >= len("negative") + 1 for EOS
tgt = tokenizer(label, max_length=16, ...)

# generation -- ByT5 needs at least 9 tokens to spell "positive" + EOS
out = model.generate(..., max_new_tokens=20)
```

ByT5 fine-tuning with more steps is ongoing. The representation similarity results above (which use the pretrained encoder directly, no fine-tuning) are complete and unaffected by this issue.

## Setup

```bash
conda env create -f environment.yml
conda activate byt5-noise
```

Or with pip:
```bash
pip install -r requirements.txt
```

## Running

### Representation similarity experiment
```bash
python noise_robustness.py \
    --data_dir  ./data \
    --out_dir   ./noise_results \
    --n_samples 300 \
    --chunk_size 256 \
    --models    byt5,t5
```

Results are saved to `noise_results/noise_results.json`.

### Task accuracy experiment
```bash
python noise_classification.py \
    --out_dir      ./task_results \
    --models       byt5,t5 \
    --train_steps  2000 \
    --batch_size   16 \
    --lr           3e-4 \
    --max_input_len 256 \
    --eval_samples 500
```

Checkpoints are cached in `task_results/` so re-running skips fine-tuning.

### On a SLURM cluster
```bash
mkdir -p logs
sbatch submit_noise.slurm   # representation similarity
sbatch submit_task.slurm    # task accuracy
```

Edit the `#SBATCH --partition` line to match your cluster. If you have a fast scratch filesystem, set `HF_HOME` to point there so model downloads are fast.

## Environment Variables

| Variable | What it does |
|---|---|
| `HF_HOME` | where HuggingFace caches model weights (set to fast storage on clusters) |
| `PYTHONUNBUFFERED=1` | makes Python print to logs in real time instead of buffering |

Models downloaded automatically on first run (~580MB for ByT5-small, ~240MB for T5-small).
