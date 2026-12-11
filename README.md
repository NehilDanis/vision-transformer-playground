# vision-transformer-playground

## Setup

The project uses [PDM](https://pdm-project.org/) and Python 3.13.

```bash
pdm install
```

## GPT (character-level, decoder-only transformer)

A small GPT is implemented in [src/bigram.py](src/bigram.py). It is trained on the Tiny Shakespeare dataset ([datasets/input.txt](datasets/input.txt)) and generates Shakespeare-like text one character at a time.

The step-by-step build-up (from a plain bigram model to the full transformer) is in [notebooks/bigram_language_model.ipynb](notebooks/bigram_language_model.ipynb).

### What's in the model

- Character-level tokenizer (each unique character in the text is a token)
- Token embeddings + learned positional embeddings
- Masked (causal) multi-head self-attention, scaled by `1/sqrt(d)`
- Feed-forward network (4× expansion, ReLU)
- Residual (skip) connections with projection layers
- Pre-norm LayerNorm in each block and a final LayerNorm
- Dropout for regularization
- `generate()` for autoregressive sampling

### How to run

Run it from the repository root, because the dataset is loaded from the relative path `datasets/input.txt`:

```bash
pdm run python src/bigram.py
```

The script will:

1. Load the text and split it 90% train / 10% validation.
2. Train for `max_iters` steps, printing train and validation loss every `eval_interval` steps:
   ```
   step 0: train loss ..., val loss ...
   step 500: train loss ..., val loss ...
   ```
3. Print 500 newly generated characters at the end.

If the dataset is missing, download it with:

```bash
wget -P datasets https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

### Hyperparameters

The hyperparameters are set at the top of [src/bigram.py](src/bigram.py):

| Name | Default | Meaning |
| --- | --- | --- |
| `batch_size` | 64 | sequences processed in parallel |
| `block_size` | 256 | maximum context length |
| `max_iters` | 5000 | training steps |
| `eval_interval` | 500 | how often to print the loss |
| `eval_iters` | 200 | batches averaged for each loss estimate |
| `learning_rate` | 3e-4 | AdamW learning rate |
| `n_embed` | 384 | embedding size |
| `n_head` | 6 | attention heads per block |
| `n_layer` | 6 | number of transformer blocks |
| `dropout` | 0.2 | dropout rate |

The script uses a CUDA GPU if one is available and otherwise falls back to the CPU. With the default settings, training on the CPU is slow. For a quick test, lower `max_iters`, `n_embed`, `n_layer` and `block_size`.

## Tests

By adding `-s` you see the print outputs in the terminal.

```bash
pdm run pytest -q -s
```
