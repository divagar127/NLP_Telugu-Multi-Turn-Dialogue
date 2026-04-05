# 🎬 NLP Telugu Multi-Turn Dialogue

> **Rasa-Guided Prompting for Culturally Grounded Telugu Dialogue Generation**
>
> A comparative study of domain-specialized prompting strategies with Gemma and Sarvam on the IndicDialogue Corpus.

---

## 📖 Overview

This project presents a **domain-specialized prompting framework** for generating contextually appropriate multi-turn dialogue in **Telugu** — a low-resource, morphologically rich Dravidian language spoken by over 80 million people. The framework is grounded in **classical Indian aesthetic theory (*rasa*)** and **Tollywood (Telugu cinema) conventions**.

We evaluate three prompting strategies of increasing analytical depth across two generation models — **Gemma 3 (1B-IT)** and **Sarvam-1** — on **10,000 anchor–positive triplets** extracted from the [IndicDialogue](https://github.com/bharadwaj1098/IndicDialogue) Telugu subset.

### Key Findings

| Model | Cosine ↑ | Jaccard ↑ | Dice ↑ | BERTScore F1 ↑ |
|---|---|---|---|---|
| **Gemma RAW** | **0.9917** | 0.0211 | 0.0411 | **0.9709** |
| Gemma CoT | 0.9823 | **0.0436** | **0.0792** | 0.9637 |
| Sarvam RAW | 0.9881 | 0.0052 | 0.0102 | 0.9680 |

**Gemma RAW** achieves the highest semantic fidelity (cosine = 0.9917, BERTScore F1 = 0.9709), while **Gemma CoT** produces significantly greater lexical overlap — revealing a striking **semantic–lexical dissociation** that challenges single-metric evaluation practices.

---

## 🏗️ Architecture

```
IndicDialogue JSONL
        │
        ▼
Telugu Purity Filter (Unicode U+0C00–U+0C7F)
        │
        ▼
Sliding-Window Segmentation (k = 5)
        │
        ▼
Anchor–Positive Triplet Construction
        │
        ▼
Stratified Sampling (N = 10,000, seed = 42)
        │
        ▼
Prompt Construction (Raw / CoT / Few-Shot)
        │
        ▼
┌───────────────────┬──────────────┐
│  Gemma 3 (1B-IT)  │   Sarvam-1   │
│  (Raw + CoT)      │   (Raw)      │
└───────────────────┴──────────────┘
        │
        ▼
MuRIL Embedding (Mean-Pooled, 768-d)
        │
        ▼
FAISS Vector DB Storage
        │
        ▼
Multi-Metric Evaluation
(Cosine, Jaccard, Dice, BERTScore F1)
        │
        ▼
Statistical Analysis & Visualization
```

---

## 📁 Project Structure

```
nlp_new-main/
│
├── pipeline.py              # Main entry point — orchestrates the full pipeline
├── config.py                # Central configuration (paths, hyperparameters)
│
├── data_loader.py           # Loads IndicDialogue JSONL data
├── data_cleaner.py          # Unicode filtering, URL/HTML removal, normalization
├── dialogue_segmenter.py    # Sliding-window multi-turn context segmentation
├── tripplet_builder.py      # Anchor–Positive triplet construction
│
├── prompt_builder.py        # Domain-specialized prompt templates (Raw, CoT, Few-Shot)
├── model_t5.py              # Gemma 3 (1B-IT) generation wrapper
├── model_sarvam.py          # Sarvam-1 generation wrapper
├── response_generator.py    # Multi-model response orchestration with checkpointing
│
├── embedder.py              # MuRIL (google/muril-base-cased) embedding module
├── vectordb_store.py        # FAISS index construction and persistence
├── similarity_metrics.py    # Cosine, Jaccard, Dice similarity computation
├── evaluator.py             # Multi-metric evaluation with BERTScore
│
├── metrics_logger.py        # CSV/JSON result logging
├── results_analyzer.py      # Descriptive statistics and summary matrices
├── statistical_analysis.py  # Paired t-test, Wilcoxon, Cohen's d analysis
├── show_results.py          # Result display and tabulation
├── visualizer.py            # Heatmap, bar chart, and violin plot generation
│
├── acl_paper.tex            # ACL-format research paper (LaTeX source)
├── acl.sty                  # ACL style file
├── acl_natbib.bst           # ACL bibliography style
├── custom.bib               # References
├── acl_paper.pdf            # Compiled research paper
│
├── requirements.txt         # Python dependencies
├── .gitignore               # Git ignore rules
│
├── IndicDialogue Dataset/   # Telugu dialogue dataset (IndicDialogue corpus)
│   └── dataset/
│       └── IndicDialogue/
│           └── Telugu/
│               └── Telugu.jsonl
│
└── outputs/                 # Generated results (gitignored)
    ├── evaluation_results.csv
    ├── results_heatmap.png
    ├── results_bar.png
    ├── results_violin.png
    ├── correlation_matrix.png
    ├── stats_descriptive.csv
    ├── stats_ttests.csv
    ├── stats_wilcoxon.csv
    ├── stats_effect_sizes.csv
    └── stats_win_rates.csv
```

---

## 🔬 Prompting Strategies

### 1. Raw Prompting
A **constraint-dense instruction** prompt (~480 tokens) encoding:
- Honorific register rules (mīru-form vs. nuvvu-form verb conjugations)
- SOV word order and agglutinative morphology rules
- Three-way dialect matching (Coastal Andhra, Rayalaseema, Telangana)
- Five cinematic genre conventions
- Code-switching calibration

### 2. Chain-of-Thought (CoT) Prompting
A **six-stage analytical scaffold** (~920 tokens) progressing through:
1. **Rasa Identification** — Dominant emotional register from 9 classical categories
2. **Relationship & Power Axis** — Speaker hierarchy → honorific form determination
3. **Genre & Scene Type** — Cinematic genre classification from lexical texture
4. **Linguistic Register** — Dialect, code-switching, and voice markers
5. **Narrative Function** — Escalation, revelation, defiance, vulnerability, etc.
6. **Final Generation** — Synthesized single Telugu spoken line

### 3. Few-Shot Prompting
Augments Raw instructions with **genre-matched gold exemplars** from authentic Telugu film transcripts, annotated with genre, dialect, and *rasa* metadata.

---

## 📊 Evaluation Metrics

| Metric | Type | Description |
|---|---|---|
| **Cosine Similarity** | Semantic | MuRIL embedding space distance |
| **Jaccard Similarity** | Lexical | Subword token set overlap |
| **Dice Coefficient** | Lexical | Intersection relative to average set size |
| **BERTScore F1** | Semantic | Token-level contextual embedding similarity |

### Statistical Testing
- **Paired t-test** and **Wilcoxon signed-rank test** for significance (all *p* < 0.001)
- **Cohen's *d*** effect sizes ranging from small (0.25) to large (3.79)
- **Win rate analysis** across 10,000 samples

---

## 🧠 Models Used

| Model | Parameters | Type | Purpose |
|---|---|---|---|
| [Gemma 3 1B-IT](https://ai.google.dev/gemma) | ~1B | Decoder-only (Google) | Dialogue generation (Raw + CoT) |
| [Sarvam-1](https://www.sarvam.ai/) | ~2B | Decoder-only (Sarvam AI) | Dialogue generation (Raw) |
| [MuRIL](https://huggingface.co/google/muril-base-cased) | ~237M | BERT-based (Google) | Text embedding & BERTScore |
| [FAISS](https://github.com/facebookresearch/faiss) | — | Vector index (Meta) | Similarity retrieval |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- CUDA-compatible GPU (recommended: 24GB+ VRAM)
- Git

### Installation

```bash
# Clone the repository
git clone https://github.com/divagar127/NLP_Telugu-Multi-Turn-Dialogue.git
cd NLP_Telugu-Multi-Turn-Dialogue

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline

```bash
python pipeline.py
```

The pipeline executes the following stages sequentially:
1. **Data Loading** — Reads Telugu JSONL from IndicDialogue
2. **Data Cleaning** — Unicode purity filtering and normalization
3. **Dialogue Segmentation** — Sliding-window context extraction (k=5)
4. **Triplet Construction** — Anchor–Positive pair creation
5. **Embedding** — MuRIL mean-pooled embeddings (768-d vectors)
6. **Vector DB** — FAISS index construction and storage
7. **Response Generation** — Gemma (Raw + CoT) and Sarvam (Raw)
8. **Evaluation** — Cosine, Jaccard, Dice, BERTScore F1
9. **Statistical Analysis** — t-tests, Wilcoxon, Cohen's d, win rates
10. **Visualization** — Heatmaps, bar charts, violin plots

### Configuration

All hyperparameters are centralized in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `context_window_size` | 5 | Sliding window size for dialogue segmentation |
| `max_samples` | 10,000 | Max triplets to process (stratified) |
| `embedding_model_name` | `google/muril-base-cased` | MuRIL embedding model |
| `t5_model_name` | `google/gemma-3-1b-it` | Gemma generation model |
| `sarvam_model_name` | `sarvamai/sarvam-1` | Sarvam generation model |
| `temperature` | 0.7 | Generation sampling temperature |
| `top_p` | 0.9 | Nucleus sampling threshold |
| `max_length` | 256 | Maximum generated tokens |
| `generation_batch_size` | 8 | Batch size for generation |
| `embedding_batch_size` | 64 | Batch size for embedding |

---

## 📈 Results Summary

### Win Rate Analysis (N = 10,000)

| Metric | Gemma RAW | Gemma CoT | Sarvam RAW |
|---|---|---|---|
| Cosine | **97.5%** | 2.4% | 0.2% |
| Jaccard | 43.0% | **57.0%** | 0.0% |
| Dice | 43.0% | **57.0%** | 0.0% |
| BERTScore F1 | **97.2%** | 2.7% | 0.1% |

### Key Insights

- **Semantic–Lexical Dissociation**: High cosine/BERTScore does not correlate with high Jaccard/Dice, challenging single-metric evaluation.
- **CoT Trade-off**: Chain-of-Thought improves lexical overlap but introduces instability and reasoning chain collapse (min cosine = 0.0).
- **Indic-First Paradox**: Sarvam-1, despite being Indic-specialized, underperforms general-purpose Gemma on all metrics.
- **Raw Stability**: Gemma RAW achieves σ = 0.0008 for cosine — extraordinary consistency across 10K samples.

---

## 📄 Research Paper

The full ACL-format research paper is included in the repository:
- **LaTeX source**: `acl_paper.tex`
- **Compiled PDF**: `acl_paper.pdf`
- **Bibliography**: `custom.bib`

---

## 🛠️ Tech Stack

- **Language**: Python 3.9+
- **Deep Learning**: PyTorch, Hugging Face Transformers
- **Embedding**: MuRIL (google/muril-base-cased)
- **Vector DB**: FAISS (faiss-cpu)
- **Evaluation**: BERTScore, custom similarity metrics
- **Visualization**: Matplotlib, Seaborn
- **Statistical Analysis**: SciPy (t-tests, Wilcoxon, Cohen's d)
- **Hardware**: Optimized for NVIDIA RTX A6000 (48GB VRAM)

---

## 📜 License

This project is for academic and research purposes.

---

## 🤝 Acknowledgments

- **IndicDialogue Corpus** — Telugu movie dialogue dataset
- **Google** — MuRIL embeddings and Gemma 3 model
- **Sarvam AI** — Sarvam-1 generation model
- **Meta** — FAISS vector similarity library
- **NVIDIA** — RTX A6000 compute infrastructure
