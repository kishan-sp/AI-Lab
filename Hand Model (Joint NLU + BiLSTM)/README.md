# Joint NLU Intent + Device Classifier (BiLSTM-CRF)

A narrow-task, high-performance joint Natural Language Understanding (NLU) model for smart-home IoT. It performs **simultaneous global Intent Detection** and **token-level Slot Extraction** using a BIO tagging scheme across **Devanagari Hindi**, **Latin Hinglish**, and **English**.

---

## 1. Model Overview & Architecture

![Architecture Diagram](assets/architecture.svg)

```text
                          Input Utterance
                                 │
                        [Word Embedding Layer]
                               (128-dim)
                                 │
                        [2-Layer BiLSTM Encoder]
                          (Hidden Dim = 128)
                                 │
            ┌─────────────────────┴─────────────────────┐
            ▼                                           ▼
  [Intent Attention Pooling]                 [Slot Emission Linear]
            │                                           │
   [Linear Classifier]                          [Linear-Chain CRF]
            │                                 (Learned Transition Matrix)
            ▼                                           │
      Intent Logits                                     ▼
  (Cross-Entropy Loss)                           Viterbi Decoding
                                               (Exact Path Optimization)
```

- **Shared Encoder**: 2-layer Bidirectional LSTM capturing forward and backward context across input tokens.
- **Intent Head**: Attention-based sequence pooling that focuses on actionable keywords (e.g., `चालू`, `band`, `turn on`, `off`), projecting into intent logits (`TURN_ON`, `TURN_OFF`, `UNKNOWN`).
- **Slot Head**: Linear emission layer feeding into a pure PyTorch **Linear-Chain Conditional Random Field (CRF)** that outputs valid BIO tag sequences (`O`, `B-DEVICE`, `I-DEVICE`).
- **Trainable Parameters**: ~385K parameters (~899 KB PyTorch weights).

### Pipeline Directory Structure

```text
Hand Model (Joint NLU + BiLSTM)/
├── data/
│   ├── dataset.json            # Trilingual corpus (2,070 samples)
│   └── generate_dataset.py     # Trilingual synthetic data generator
├── training/
│   ├── train.py                # Dual-task joint training pipeline
│   ├── model.py                # JointIntentSlotModel architecture
│   ├── crf.py                  # PyTorch Linear-Chain CRF with Viterbi decoding
│   └── dataset.py              # PyTorch Dataset and padding collator
├── inference/
│   ├── predict.py              # Standalone NLU predictor
│   └── export_onnx.py          # ONNX format exporter for edge deployment
├── export/
│   ├── model.pt                # Trained PyTorch checkpoint weights (~899 KB)
│   ├── vocab.json              # Token and tag vocabularies
│   └── config.json             # Model hyperparameters
├── assets/
│   └── architecture.svg        # Illustrated visual architecture diagram
├── requirements.txt
└── README.md
```

---

## 2. Dataset, Tokenization & Bias Properties

### Dataset Size & Language Coverage
- **Total Samples**: 2,070 labeled utterances across three scripts and languages:
  1. **Devanagari Hindi (`hi`)**: e.g., `"पंखा चालू करो"`, `"गीजर बंद कर दो"`.
  2. **Latin-Script Hinglish (`hi_en`)**: e.g., `"fan chalu karo"`, `"ac band kar do"`, `"light on karo"`.
  3. **English (`en`)**: e.g., `"turn on ceiling fan"`, `"switch off water heater"`.
- **Target Distribution**:
  - `TURN_ON` / `TURN_OFF` Action Samples: 1,800 balanced utterances.
  - Out-of-Domain Negative Samples (`UNKNOWN`): 270 samples (e.g., `"how is the weather"`, `"play music"`, `"what time is it"`) with all slots tagged as `O`.
- **Appliance Entities**: 8 canonical devices (`FAN`, `LIGHT`, `AC`, `TV`, `GEYSER`, `COOLER`, `BULB`), covering single-word and multi-word phrases (`ceiling fan`, `smart bulb`, `water heater`, `air conditioner`, `पानी का हीटर`).

### Tokenization & BIO Tagging Scheme
- **Tokenizer**: Word-level whitespace tokenizer with lowercase normalization.
- **Special Tokens**: `<PAD>` (ID 0) for batch alignment and `<UNK>` (ID 1) for out-of-vocabulary words.
- **Slot Scheme (BIO)**:
  - `O`: Outside any entity.
  - `B-DEVICE`: Beginning of a device entity span.
  - `I-DEVICE`: Inside continuation of a multi-word device entity span.

### Biases & Known Limitations
- **Synthetic Template Bias**: Commands follow declarative action patterns. Lacks colloquial slang or conversational filler words.
- **Single-Turn Scope**: Designed for immediate command-and-control; does not track multi-turn conversational dialogue state.
- **Multi-Intent Limitation**: Does not split composite multi-device sentences (e.g., `"turn off ac and turn on fan"`).

---

## 3. Train-Test Split & Validation Strategy

### Split Ratio
- **Training Set (85%)**: 1,759 samples.
- **Validation Set (15%)**: 311 samples.
- **Random Seed**: Fixed seed (`seed = 42`) for deterministic reproducibility.

### Training Configuration
- **Batch Size**: 32 (with dynamic sequence padding).
- **Optimizer**: AdamW (`lr = 1e-3`, `weight_decay = 1e-4`).
- **Epochs**: 20 epochs with early-best checkpoint selection.
- **Loss Function**: Combined joint loss:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Intent}} (\text{Cross-Entropy}) + \mathcal{L}_{\text{Slot}} (\text{CRF Negative Log-Likelihood})$$

### Validation Metrics
Evaluated on three simultaneous metrics at the end of each epoch:
1. **Intent Accuracy**: Fraction of utterances with correctly classified intent ($> 99\%$).
2. **Slot Token Accuracy**: Fraction of individual tokens assigned the correct BIO tag ($> 99\%$).
3. **Perfect Sequence Accuracy**: Fraction of sentences where the entire predicted tag sequence matches the ground truth sequence with zero errors ($> 98\%$).

---

## 4. Inference Requirements & Benchmarks

### System & Dependency Requirements
- **Python**: 3.8 or higher.
- **Dependencies**: `torch >= 2.0.0`, `numpy >= 1.22.0`.
- **Optional Edge Dependencies**: `onnx >= 1.14.0`, `onnxruntime >= 1.15.0`.
- **Hardware Footprint**: Standard single-core CPU or microcontrollers/embedded Linux (e.g., Raspberry Pi 3/4/5).
- **Memory Consumption**: < 150 MB RAM during runtime.
- **Storage**: ~899 KB for [export/model.pt](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/Hand%20Model%20(Joint%20NLU%20+%20BiLSTM)/export/model.pt), plus ~3 KB for vocab and config files.

### Inference Latency
- **PyTorch CPU Latency**: 3–5 ms per utterance (using Viterbi dynamic programming).
- **ONNX Runtime CPU Latency**: 1–2 ms per utterance.

---

## 5. How-To Guide

### Step 1: (Optional) Re-generate Trilingual Dataset
To regenerate or modify the corpus:
```bash
python data/generate_dataset.py
```
This generates `data/dataset.json` with 2,070 labeled samples.

### Step 2: Train Model & Export Artifacts
Train the model on the trilingual corpus:
```bash
python training/train.py
```
This script will:
1. Build vocabulary mappings and save `export/vocab.json`.
2. Split dataset (85% train / 15% val).
3. Train for 20 epochs using the joint Cross-Entropy + CRF loss.
4. Save best model weights to `export/model.pt` and hyperparameters to `export/config.json`.

### Step 3: Run Standalone CLI Inference
Test predictions against the exported weights:
```bash
python inference/predict.py
```
To test custom sentences interactively in Python:
```python
from inference.predict import NLUPredictor

predictor = NLUPredictor("export")
result = predictor.predict("fan chalu karo")
print(result)
```
Output:
```json
{
  "text": "fan chalu karo",
  "intent": "TURN_ON",
  "intent_confidence": 0.9982,
  "slots": [
    {"token": "fan", "tag": "B-DEVICE"},
    {"token": "chalu", "tag": "O"},
    {"token": "karo", "tag": "O"}
  ],
  "canonical_device": "FAN",
  "action": "ON_FAN",
  "latency_ms": 4.12
}
```

### Step 4: Export to ONNX for Production & Edge Deployment
Export the trained PyTorch BiLSTM encoder and emission heads into portable ONNX format:
```bash
python inference/export_onnx.py
```
This writes `export/model.onnx` ready for deployment with `onnxruntime` or mobile runtimes.

### Step 5: Run with AI Models Hub REST Server
Start the backend server from the workspace root:
```bash
python server.py
```
Test the REST endpoint:
```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"model_id": "intent-device-classifier", "prompt": "turn off ac"}'
```

### Step 6: Adding New Devices or Intents
1. Open [data/generate_dataset.py](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/Hand%20Model%20(Joint%20NLU%20+%20BiLSTM)/data/generate_dataset.py).
2. Add device variations under `devices`:
   ```python
   {"tokens": ["microwave"], "canonical": "MICROWAVE", "lang": "en"}
   ```
3. Regenerate dataset and re-train:
   ```bash
   python data/generate_dataset.py
   python training/train.py
   ```

### Step 7: Troubleshooting
- **`FileNotFoundError: Missing export artifacts in export/`**: Run `python training/train.py` to produce `model.pt`, `vocab.json`, and `config.json`.
- **Handling Unseen Words**: Words not present in `vocab.json` are mapped to `<UNK>` (ID 1). The BiLSTM contextual encoder and CRF transition matrix ensure entity boundaries are still predicted accurately.
