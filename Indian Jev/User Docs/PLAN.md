# Indian Jev — Architecture & Plan of Action

System One Model for Indian use cases (v1: **English + Roman Hindi / Hinglish**), starting with **RAG Invocation / Gating**.

## Architecture Overview

- **Backbone:** `unsloth/gemma-3-1b-it` (ungated text-only Gemma 3, 32K context) with `lm_head` removed (0% hallucination, 0% type errors).
- **Input Budget:** Capped at **1K–2K tokens** (`KBMetadata` + rolling summary of older turns + last 6–10 turns + current query).
- **Parallel Decision Heads:**
  1. `needs_rag` (**Noul**): binary boolean + calibrated probability.
  2. `query_type` (**Choice**): 4-class (`greeting_chitchat`, `general_knowledge`, `private_docs_rag`, `clarification_needed`) + calibrated probabilities.
  3. `confidence_score` (**Score**): scalar `[0.0, 1.0]`.
- **Training & Calibration:** Teacher LLM soft-probability distillation using **KL-Divergence + Brier Score loss** via LoRA on Colab T4, followed by **Temperature Scaling** on a held-out calibration set.

---

## Plan of Action (Q&A Decisions)

### Step 1: Define Schema & Input Formatter

- **Q:** What languages/scripts must Indian-Jev v1 support?
  - **A:** English and Hindi (both Roman / Hinglish).
- **Q:** What structured decisions should it output in parallel?
  - **A:** `needs_rag`, `query_type`, `confidence_score`.
- **Q:** What input state does it receive, and what is the context cap?
  - **A:** Full conversation history + KB metadata, capped at **1K–2K tokens** (via rolling summary + recent turns) so local CPU latency stays practical (~120–300ms).

### Step 2: Build Synthetic + Indic Calibration Dataset

- **Q:** How will we get training data and probabilities without existing logs?
  - **A:** Teacher LLM distillation generating diverse English/Hinglish multi-turn chats + KB metadata with soft probability labels + public Indic QA datasets.

### Step 3: Implement & Train Parallel-Head Gemma Model

- **Q:** What backbone and training compute will we use?
  - **A:** `unsloth/gemma-3-1b-it` backbone trained with 4-bit QLoRA on free **Colab T4 GPU** (code maintained locally).
- **Q:** Which loss functions train calibrated probabilities?
  - **A:** **KL-Divergence** (learns teacher uncertainty) + **Brier Score** (penalizes overconfident wrong answers).

### Step 4: Post-Training Calibration (Temperature Scaling)

- **Q:** Why ensure `prob = 0.85` means ~85% accuracy?
  - **A:** Downstream `if/else` code thresholds depend on honest probabilities. Temperature Scaling divides logits by learned scalar $T$ on a 10% validation split so confidence matches real accuracy.

### Step 5: Quantize & Deploy for Local CPU / Edge

- **Q:** What is the optimization target?
  - **A:** Performance & calibration first, then INT8 ONNX export/quantization for local CPU/edge.
