# LLM Data Pipeline & GPT from Scratch

**A small GPT written from scratch, then a French training dataset built from raw web data to make a fixed model as good as possible.**

Individual project for the ECE Paris Intelligence Lab (October to November 2026). In the final competition, the model and the compute budget were the same for everyone: only the data could make a difference.

## Results

Same model, same 100M training tokens, only the data (and the tokenizer trained on it) changes. Measured in **bits per byte (BPB)** on the public validation set. Lower is better.

| Training data | BPB | Gain |
|---|---:|---:|
| Raw text | 1.3538 | |
| + cleaning and language filtering | 1.3340 | −0.0198 |
| + deduplication and quality filters | 1.3304 | −0.0036 |
| + new sources (Project Gutenberg, Wikinews) | 1.3028 | −0.0276 |
| + repaired line breaks in the books | 1.2905 | −0.0123 |
| + tokenizer trained on the new mix | 1.2874 | −0.0031 |
| **+ many book excerpts instead of a few whole books** | **1.2767** | **−0.0107** |

**What I learned:** cleaning and source diversity did most of the work. Gaps under about 0.005 BPB are within the noise I measured between runs, so I don't read much into them. The final recipe was confirmed with a second seed (1.2786). The score on the hidden test set is not known.

## What's inside

### 1. A GPT, piece by piece

- A tiny autograd engine, with gradients checked against PyTorch
- A bigram baseline and a byte-level BPE tokenizer
- A decoder-only transformer with causal multi-head attention, in PyTorch

Trained on Molière's plays, it went from 3.35 BPB (bigram) to **1.82**, then **1.41** after pre-training on my own dataset.

### 2. A data pipeline

```mermaid
flowchart LR
    A[Common Crawl<br>+ open sources] --> B[Clean<br>+ language ID]
    B --> C[Deduplicate<br>exact + MinHash/LSH]
    C --> D[Quality<br>filters]
    D --> E[Mix sources]
    E --> F[Tokenize<br>BPE 8,192]
    F --> G[Train<br>+ evaluate]
```

Every step had to prove its worth in an ablation study. Personal-data masking was built and tested too, but it showed no measurable gain and is not in the final dataset.

Final mix: 40% Wikipedia, 25% Gutenberg, 15% Common Crawl, 15% French National Assembly debates, 5% Wikinews.

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                               # Python 3.12 and dependencies
uv run python scripts/fetch_moliere.py                # Molière corpus, from Wikisource
uv run pytest                                         # tests
uv run python -m pipeline.regenerate --mix M4 --dry-run   # show the pipeline steps
```

Without `--dry-run`, the last command downloads and processes tens of gigabytes.

## Repository

| Folder | Content |
|---|---|
| [`minigpt/`](minigpt) | Autograd, bigram, BPE, transformer, training |
| [`pipeline/`](pipeline) | Collection, cleaning, deduplication, quality, mixing |
| [`report/`](report) | Ablation report, dataset datasheet, training curves |
| [`sources/`](sources) | One sheet per data source: origin, licence, risks |
| [`Kaggle submissions/`](Kaggle%20submissions) | Log of every training run |
| [`tests/`](tests) | Tests for the model and the pipeline |

Code comments and reports are in French. Start with the [ablation report](report/ablation.md) or the [datasheet](report/datasheet.md).

## Licence

Code under the [MIT licence](LICENSE). Datasets are not included and keep the licence of their source.
