# POS Tagging for Code-Mixed Text

## Using the ICON Code-Mixed Dataset

A complete end-to-end NLP research pipeline for Part-of-Speech (POS) tagging on code-mixed (Hindi-English) social media text. Compares traditional machine learning and deep learning approaches.

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Setup & Installation](#setup--installation)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [Models](#models)
7. [Usage](#usage)
8. [Results](#results)
9. [Error Analysis](#error-analysis)
10. [Citation](#citation)

---

## Overview

Code-mixing (or code-switching) is the phenomenon where speakers alternate between two or more languages within a single conversation or sentence. This is extremely common in multilingual societies, especially on social media platforms.

**Challenges addressed:**
- Transliterated text (Hindi written in Roman script)
- Non-standard spelling and social media artifacts
- Language switching at arbitrary points in sentences
- Limited labeled data for code-mixed text

**This project implements and compares 5 models:**

| Model | Type | Description |
|-------|------|-------------|
| Majority Baseline | Statistical | Most frequent tag per token |
| CRF | Traditional ML | Conditional Random Fields with handcrafted features |
| BiLSTM | Deep Learning | Bidirectional LSTM with embeddings |
| BiLSTM-CRF | Deep Learning | BiLSTM encoder + CRF decoder |
| XLM-RoBERTa | Transformer | Fine-tuned multilingual transformer |

---

## Project Structure

```
NLP/
├── data/
│   ├── generate_dataset.py      # Synthetic dataset generator
│   ├── hi_en_train.conll         # Training data (CoNLL format)
│   ├── hi_en_val.conll           # Validation data
│   ├── hi_en_test.conll          # Test data
│   └── dataset_stats.json        # Dataset statistics
├── notebooks/
│   └── eda.py                    # Exploratory Data Analysis
├── src/
│   ├── __init__.py
│   ├── preprocessing.py          # Data loading & preprocessing
│   ├── features.py               # Feature engineering for CRF
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline.py           # Majority tag baseline
│   │   ├── crf_model.py          # CRF model
│   │   ├── bilstm.py             # BiLSTM model
│   │   ├── bilstm_crf.py         # BiLSTM-CRF model
│   │   └── transformer.py        # XLM-RoBERTa fine-tuning
│   ├── train.py                  # Unified training script
│   ├── evaluate.py               # Evaluation & analysis
│   └── inference.py              # Inference pipeline
├── results/                      # Saved models, plots, reports
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.9+
- pip

### Installation

```bash
# Clone / navigate to the project
cd NLP

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### GPU Support

The pipeline auto-detects available hardware:
- **NVIDIA GPU**: CUDA (fastest for transformer training)
- **Apple Silicon**: MPS acceleration
- **CPU**: Works for all models, but transformer training will be slow

---

## Dataset

### Format (CoNLL)

Each line contains: `token\tlanguage_tag\tpos_tag`

Sentences are separated by blank lines.

```
yeh     hi      PRON
movie   en      NOUN
really  en      ADV
amazing en      ADJ
thi     hi      VERB
.       univ    PUNCT
```

### Language Tags
- `hi` — Hindi (transliterated)
- `en` — English
- `univ` — Universal (punctuation, symbols)

### POS Tagset (Universal Dependencies)
`NOUN`, `VERB`, `ADJ`, `ADV`, `PRON`, `DET`, `ADP`, `CONJ`, `PART`, `NUM`, `PUNCT`, `X`

### Generate Synthetic Dataset

```bash
python data/generate_dataset.py
```

This generates ~8,000 sentences with realistic code-mixing patterns. To use the real ICON dataset, simply place your `.conll` files in the `data/` directory following the naming convention `hi_en_{train|val|test}.conll`.

---

## Methodology

### 1. Data Preprocessing
- **Normalization**: Lowercasing, repeated character reduction, social media token handling
- **Vocabulary**: Token and tag vocabularies with PAD/UNK special tokens
- **Batching**: Dynamic padding with attention masks for neural models

### 2. Feature Engineering (CRF)
40+ features per token:
- Word identity, prefixes/suffixes (1-3 chars)
- Capitalization patterns, digit/punctuation indicators
- Social media markers (@mentions, #hashtags)
- Context window (±2 words)
- Language switch detection
- Vowel ratio (Hindi transliteration indicator)

### 3. Model Architectures

**BiLSTM**: Embedding(128) → BiLSTM(256×2 layers) → Dropout(0.5) → Linear

**BiLSTM-CRF**: Same encoder + CRF layer with learned transition matrix, Viterbi decoding

**XLM-RoBERTa**: Pretrained `xlm-roberta-base` with token classification head, subword-to-word alignment

### 4. Training
- **Early stopping** with configurable patience
- **Learning rate scheduling**: ReduceLROnPlateau (LSTM), Linear warmup (Transformer)
- **Gradient clipping**: Max norm 5.0 (LSTM), 1.0 (Transformer)
- **Reproducibility**: Fixed random seeds across all frameworks

---

## Usage

### Run EDA
```bash
python notebooks/eda.py
```

### Train Individual Models
```bash
python src/train.py --model baseline
python src/train.py --model crf
python src/train.py --model crf --tune              # With hyperparameter tuning
python src/train.py --model bilstm --epochs 20
python src/train.py --model bilstm_crf --epochs 20
python src/train.py --model transformer --transformer-epochs 5
```

### Train All Models
```bash
python src/train.py --model all
```

### Inference
```bash
python src/inference.py --model crf --sentence "yeh bohot accha hai bro"
python src/inference.py --model bilstm --sentence "I think yeh important hai"
python src/inference.py --model transformer --sentence "kya plans hain weekend ke liye"
```

### Key CLI Arguments
| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `all` | Model to train |
| `--epochs` | `15` | Training epochs (LSTM models) |
| `--batch-size` | `64` | Batch size |
| `--lr` | `0.001` | Learning rate |
| `--patience` | `5` | Early stopping patience |
| `--tune` | `false` | Enable CRF hyperparameter tuning |
| `--transformer-epochs` | `5` | Transformer training epochs |
| `--transformer-lr` | `2e-5` | Transformer learning rate |

---

## Results

After training, results are saved to `results/`:
- `all_results.json` — Metrics for all models
- `comparison.txt` — Side-by-side comparison table
- `comparison_chart.png` — Bar chart comparison
- `confusion_*.png` — Confusion matrices per model
- `training_*.png` — Training curves per model
- `errors_*.json` — Error analysis per model

---

## Error Analysis

The pipeline automatically analyzes:
- **Most common confusion pairs** (e.g., NOUN↔VERB)
- **Errors at code-switching boundaries**
- **Errors by language** (Hindi vs English tokens)
- **Errors by sentence position** (beginning/middle/end)
- **Per-tag accuracy** breakdown

---

## Citation

### ICON Shared Task
```bibtex
@inproceedings{pimpale2016icon,
  title={ICON 2015/2016 Shared Task: POS Tagging for Code-Mixed Indian Social Media Text},
  author={The ICON Shared Task Organizers},
  booktitle={Proceedings of ICON},
  year={2016}
}
```

### Pretrained Models
```bibtex
@inproceedings{conneau2020xlmr,
  title={Unsupervised Cross-lingual Representation Learning at Scale},
  author={Conneau, Alexis and others},
  booktitle={Proceedings of ACL},
  year={2020}
}
```

### Libraries
- PyTorch: https://pytorch.org
- Hugging Face Transformers: https://huggingface.co/transformers
- sklearn-crfsuite: https://sklearn-crfsuite.readthedocs.io
- seqeval: https://github.com/chakki-works/seqeval

---

## License

This project is for educational and research purposes.
