# ⚖️ LegalWork.AI — Legal NLP Research

> **Domain-adapted transformer models for summarizing lengthy legislative bills and judicial documents.**

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging%20Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Anurag33Gaikwad)
[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/anuraggaikwad33/nlp-project)

**[Application demo](https://legalsum.vercel.app/)** · **[Frontend](https://github.com/AnuragG-007/nlp-legal-document-summarizer)** · **[FastAPI backend](https://github.com/AnuragG-007/legal-doc-summarizer-backend)** · **[Evaluation details](docs/EVALUATION.md)**

---

## Overview

Legal documents are frequently long, densely structured and rich in terminology, citations and cross-section dependencies. Extracting a few sentences can preserve wording, but often misses context; conventional encoder-decoder models can lose information when inputs exceed their context window.

LegalWork.AI explores both **extractive** and **abstractive** summarization to make legal texts easier to navigate. This repository focuses on the research, data preparation, fine-tuning and evaluation behind the application, rather than duplicating its frontend or API.

- Seven classical extractive baselines on BillSum.
- Domain-adapted PEGASUS and Longformer Encoder-Decoder (LED) checkpoints.
- Token-aware sentence chunking for PEGASUS and adaptive paragraph chunking for LED.
- Resumable sequence-to-sequence training with mixed precision and gradient accumulation.
- Lexical and semantic evaluation, including the limitations of experimental protocols.
- Separate experimental LED checkpoint for Indian judicial judgments.

## System architecture

```mermaid
flowchart TD
    A[Legal document] --> B[Text extraction and cleaning]
    B --> C[Document type and model selection]
    C --> D[Legislative bills]
    C --> E[Judicial documents]
    D --> F[Legal-PEGASUS]
    D --> G[Legal-LED BillSum]
    E --> H[Legal-LED Judgments - experimental]
    F --> I[Sentence-aware token chunking]
    G --> J[Long-context paragraph chunking]
    H --> J
    I --> K[Chunk summarization and merge]
    J --> L[Chunk summaries and hierarchical refinement]
    K --> M[Readable summary]
    L --> M
```

The application architecture is summarized above. The notebooks in this repository document the offline experiments; the application-specific document ingestion, routing and inference logic lives in the companion repositories.

## Research workflow

### 1. Preprocessing and extractive baselines

The BillSum preprocessing notebook cleans legislative text, detects section boundaries, performs NLTK tokenization, and identifies patterns such as U.S. Code citations, public law references and appropriation amounts. It produces JSONL records with `clean_text`, `clean_summary`, section information, entities and document statistics.

The saved notebook run processed **18,949 training records** and **3,269 official test records** successfully. On the test set, the average document-to-summary character compression ratio was approximately **11.1×**.

| Baseline | Approach |
|---|---|
| LEAD | First sentences |
| SumBasic | Word-frequency ranking |
| LSA | Latent semantic analysis |
| TextRank | Graph-based ranking |
| LexRank | Graph centrality |
| Luhn | Significant-word clustering |
| TF-IDF | Sentence importance via term weights |

### 2. Abstractive models

| Model | Base checkpoint | Training sequence limits in supplied notebooks |
|---|---|---|
| Legal-PEGASUS BillSum | [nsi319/legal-pegasus](https://huggingface.co/nsi319/legal-pegasus) | 1,024 input / 512 target tokens |
| Legal-LED BillSum | [nsi319/legal-led-base-16384](https://huggingface.co/nsi319/legal-led-base-16384) | 4,096 input / 768 target tokens |
| Legal-LED Judgments | [nsi319/legal-led-base-16384](https://huggingface.co/nsi319/legal-led-base-16384) | Long-context experiment described in the project report; training notebook not included |

PEGASUS handles lengthy inputs by combining sentences into token-budgeted chunks and generating partial summaries. LED supports a substantially larger architectural context window (16,384 tokens), and its evaluator groups paragraphs, applies adaptive overlapping token windows for very long sections, generates chunk summaries and performs a second generation pass.

### 3. Fine-tuning

The provided training notebooks use Hugging Face `Seq2SeqTrainer`, dynamic batch padding, FP16 and gradient accumulation. They represent resumed training stages, not a complete from-scratch training pipeline.

| Setting | PEGASUS resumed run | LED BillSum resumed run |
|---|---:|---:|
| Previous + additional epochs | 6 + 2 | 2 + 4 |
| Learning rate | 2e-5 | 5e-6 |
| Per-device batch size | 1 | 1 |
| Gradient accumulation | 4 | 8 |
| FP16 | Yes | Yes |

LED's final notebook uses 10,000 training and 1,895 validation examples; its resume stage also uses label smoothing, 600 warmup steps and gradient clipping. Historical configurations in the academic report differ from the saved resume-stage notebooks.

## Evaluation results

### Abstractive summarization

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 |
|---|---:|---:|---:|---:|
| Legal-PEGASUS BillSum | 0.5454 | 0.3464 | 0.4064 | **0.8861** |
| Legal-LED BillSum | 0.5179 | 0.3432 | 0.4067 | 0.8896* |
| Legal-LED Judgments (experimental) | 0.4155 | 0.1975 | 0.2404 | 0.8566† |

ROUGE values are historical figures transcribed from the academic report. PEGASUS BERTScore is from the supplied 500-document evaluation notebook. LED BillSum BERTScore is from the supplied 1,000-document notebook (not the report's inconsistent 0.8996 figure).

\* **Reference-assisted evaluation:** the LED evaluator ranks partial summaries using the human reference before final generation, so 0.8896 is not an unbiased estimate of reference-free inference. It is an experimental result, not a production benchmark. The sample counts also differ, so these scores should not be treated as a controlled head-to-head ranking.

† Judicial results are report-only; the judgment training and evaluation notebooks are not present in the submission.

The extractive notebook additionally calculates unique-token overlap recall and a simplified ROUGE-L proxy rather than standard ROUGE F1. See [evaluation details](docs/EVALUATION.md) for the baseline table and protocol notes.

## Published models

The submission identifies these Hugging Face model repositories:

| Model | Checkpoint |
|---|---|
| LED BillSum | [legal-led-billsum-summarization](https://huggingface.co/Anurag33Gaikwad/legal-led-billsum-summarization) |
| PEGASUS BillSum | [legal-pegasus-billsum-summarization](https://huggingface.co/Anurag33Gaikwad/legal-pegasus-billsum-summarization) |
| LED Judgments | [legal-led-judgment-summarizer-16384](https://huggingface.co/Anurag33Gaikwad/legal-led-judgment-summarizer-16384) |

## Repository structure

```text
LegalWork-AI-Research/
├── notebooks/
│   ├── extractive/
│   │   └── nlp-project-extractive.ipynb
│   └── abstractive/
│       ├── nlp-legalpegasus-finetuning.ipynb
│       ├── nlp-legal-pegasus-evaluator.ipynb
│       ├── led-finetuner.ipynb
│       └── led-evaluator.ipynb
├── docs/
│   └── EVALUATION.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproduce the experiments

The original Kaggle notebooks contain historical runs, outputs and environment details:

| Experiment | Notebook |
|---|---|
| Legal preprocessing and extraction | [Kaggle](https://www.kaggle.com/code/anuraggaikwad33/nlp-project) |
| PEGASUS fine-tuning | [Kaggle](https://www.kaggle.com/code/anuraggaikwad33/nlp-legalpegasus-finetuning) |
| PEGASUS evaluation | [Kaggle](https://www.kaggle.com/code/anuraggaikwad33/nlp-legal-pegasus-evaluator) |
| LED fine-tuning | [Kaggle](https://www.kaggle.com/code/ankylmao/led-finetuner) |
| LED evaluation | [Kaggle](https://www.kaggle.com/code/ankylmao/led-evaluator) |

For local inspection:

```bash
git clone https://github.com/AnuragG-007/LegalWork-AI-Research.git
cd LegalWork-AI-Research
python -m venv .venv
# Activate .venv using the command appropriate for your OS.
python -m pip install -r requirements.txt
jupyter lab
```

**Before running:** supply the BillSum JSONL dataset, prepare separate training and validation splits, and update the hard-coded `/kaggle/input/` and `/kaggle/working/` paths. Training requires appropriate GPU resources, a compatible CUDA/PyTorch installation, and the expected earlier checkpoints for resume stages. The requirements file lists dependencies, not a validated frozen environment. The notebooks retain their original source; saved outputs and environment-specific metadata have been removed for cleaner version control. No full retraining or metric recomputation was performed when publishing this research archive.

## Limitations & future work

- Evaluate LED with reference-free chunk ranking and a single, fixed held-out split.
- Replace simplified extractive overlap calculations with standard ROUGE scoring.
- Add factual consistency, citation preservation and legal-expert evaluation.
- Expand judgment training data and implement rhetorical-role-aware summarization.
- Publish reproducible configurations, seeds and a pinned environment for each experiment.

LegalWork.AI is an academic research prototype, not a substitute for reading the source document or obtaining qualified legal advice. Generated summaries can omit or misstate material details.

## Credits

Developed as a Mini Project at **Indian Institute of Information Technology, Nagpur**, July–December 2025.

- Anurag Gaikwad
- Akshat Gupta
- Ishwari Kapse

Supervised by Ms. Roma Goel. The original submission includes a joint academic report and presentation. This public research repository documents the technical material without publishing institutional submission forms or student identifiers.

## References

- [Legal Case Document Summarization: Extractive and Abstractive Methods and their Evaluation](https://arxiv.org/abs/2210.07544)
- [Applicability of Large Language Models and Generative Models for Legal Case Judgement Summarization](https://arxiv.org/abs/2407.12848)
- [BillSum: A Corpus for Automatic Summarization of US Legislation](https://github.com/FiscalNote/BillSum)
- [PEGASUS](https://huggingface.co/docs/transformers/model_doc/pegasus) and [Longformer Encoder-Decoder](https://huggingface.co/docs/transformers/model_doc/led)
