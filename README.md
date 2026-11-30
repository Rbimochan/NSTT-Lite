<div align="center">

# NSTT-Lite — Nepali Speech-to-Text (Lite)

**A lightweight, deployment-focused Nepali ASR system — Whisper-Small fine-tuning + speaker-gender classification + a Faster-Whisper deployment benchmark**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-🤗%20Transformers-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Whisper](https://img.shields.io/badge/Model-Whisper--Small-412991?logo=openai&logoColor=white)](https://huggingface.co/openai/whisper-small)
[![Deploy](https://img.shields.io/badge/Deploy-CTranslate2%20%2F%20Faster--Whisper-0aa)](https://github.com/OpenNMT/CTranslate2)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*A leaner, rescoped rebuild of [NSTT](https://github.com/Rbimochan/NSTT) — same low-resource Nepali ASR foundation, extended into a two-task study with a production-style efficiency benchmark.*

</div>

---

## Why this project

Nepali (~32M speakers) is **low-resource** for speech technology: general multilingual models degrade sharply in zero-shot transcription, and most work stops at a single accuracy number. NSTT-Lite goes further on two fronts that matter for both research and deployment:

1. **Does transfer learning actually help?** — quantify the WER/CER gain from fine-tuning Whisper-Small on Nepali *against open zero-shot baselines*.
2. **Is there usable signal in the encoder itself?** — probe whether Whisper's own representations carry speaker information.
3. **Can it ship?** — benchmark the fine-tuned model for real deployment (size, latency) via CTranslate2 / Faster-Whisper.

## The two tasks

| | **Task 1 — ASR** | **Task 2 — Speaker-gender classification** |
|---|---|---|
| **Goal** | Transcribe Nepali speech | Predict speaker gender from Whisper's encoder embeddings |
| **Approach** | Fine-tune Whisper-Small (HF `Trainer`) on OpenSLR SLR54 | Lightweight MLP head on mean-pooled encoder embeddings |
| **Metric** | WER / CER (via `jiwer`) | Accuracy vs. a majority-class baseline |
| **Honesty note** | Compared only to **open, reproducible** models — no closed commercial systems | Labels are **acoustic F0 pseudo-labels, not ground truth** — a stated limitation, not hidden |

> **Research framing:** this is positioned as an *open, reproducible Nepali ASR fine-tuning + efficiency study* — **not** a claim of new state-of-the-art. That honesty is deliberate.

## Evaluation design

**Task 1 — baselines (open models only):**

| Model | Role |
|-------|------|
| Whisper-Small (zero-shot) | Primary baseline — the gap fine-tuning must close |
| Whisper-Medium (zero-shot) | Scaling reference |
| MMS-1b-all (zero-shot) | Alternative multilingual ASR family |
| **Whisper-Small (fine-tuned)** | **The contribution** — measured as Δ WER vs. zero-shot |

Reported per model: **WER%, CER%, params, size (MB), RTFx** (real-time factor) — so accuracy and efficiency are read together.

**Task 2:** encoder-embedding classifier vs. majority-class baseline (tests whether the representations carry *any* usable speaker signal).

**Deployment benchmark:** CTranslate2 / Faster-Whisper conversion → latency per utterance and size reduction, framing the accuracy–size–latency trade-off as the originality angle.

## Project status — honest by design

> ⚠️ **No model metrics exist yet.** Fine-tuning and evaluation have not been run, so **this README contains no WER/CER/accuracy numbers** — and won't until a real training run produces them. What's complete is the engineering scaffold: a modular `src/` pipeline, a speaker-disjoint data design, and a documented 10-stage plan. Numbers land here once baseline evaluation and fine-tuning complete.

This mirrors the project's own technical-report draft, in which every result is explicitly a placeholder pending real runs — no fabricated metrics.

## Methodology

```
OpenSLR SLR54  ─▶  audio preprocess (16 kHz mono)  ─▶  Devanagari text normalize (NFC)
   ─▶  speaker-disjoint split (80/10/10)  ─▶  zero-shot baselines  ─▶  fine-tune Whisper-Small
   ─▶  evaluate (WER/CER)  ─▶  Task 2: encoder-embedding gender classifier  ─▶  deployment benchmark
```

- **Dataset:** [OpenSLR SLR54](https://openslr.org/54/) (~157k utterances / ~165 hrs; CC BY-SA 4.0). A representative **10–20 hr subset** keeps it tractable on free Colab GPUs.
- **Speaker-disjoint splitting** — speakers in train never appear in val/test, preventing the speaker leakage that silently inflates reported WER.

## Repository layout

```
NSTT-Lite/
├── src/          # pipeline, preprocessing, manifests, splits, slr54, training, evaluation, error_analysis
├── data/         # gitignored; SLR54 subset + manifests
├── models/       # gitignored; checkpoints (Drive/Colab)
├── reports/      # WER/CER tables, error analysis (populated after runs)
└── requirements.txt
```

## Quickstart

```bash
git clone https://github.com/Rbimochan/NSTT-Lite.git
cd NSTT-Lite
pip install -r requirements.txt
```

In Google Colab (recommended for training), mount Drive and clone into it so checkpoints survive disconnects:

```python
from google.colab import drive
drive.mount("/content/drive")
!git clone https://github.com/Rbimochan/NSTT-Lite.git /content/drive/MyDrive/NSTT-Lite
```

## Roadmap

- [x] Modular `src/` pipeline + speaker-disjoint data design
- [ ] **Plan 3 — zero-shot baselines** (Whisper-Small/Medium, MMS-1b) → real numbers
- [ ] Fine-tune Whisper-Small → Δ WER vs. zero-shot
- [ ] Task 2 — encoder-embedding gender classifier vs. baseline
- [ ] CTranslate2 / Faster-Whisper deployment benchmark (latency, size)
- [ ] Streamlit demo

## Relationship to NSTT

[**NSTT**](https://github.com/Rbimochan/NSTT) is the original Whisper-Nepali ASR project (notebooks, error-analysis dashboard, test suite). **NSTT-Lite** rescopes it around a leaner, deployment-oriented two-task design and the efficiency benchmark above.

## Citation & acknowledgements

Fine-tunes [OpenAI Whisper](https://github.com/openai/whisper) (Radford et al., 2022) on [OpenSLR SLR54](https://openslr.org/54/) (Kjartansson et al., SLTU 2018). Built for ST7088CEM (Artificial Neural Networks), MSc Data Science & Computational Intelligence, Softwarica College / Coventry University.

## License

[MIT](LICENSE) © Bimochan Kunwar
