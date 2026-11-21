# Hand Model (Character-Level Transformer)

A narrow-task, character-level autoregressive GPT language model trained on targeted Hindi voice and text commands for direct smart-home appliance actuation.

---

## 1. Model Overview & Architecture

- **Architecture**: Decoder-only Causal Transformer (nanoGPT-style)
- **Parameters**: ~0.12M (~120K parameters)
- **Layers**: 2 Transformer blocks
- **Hidden Dimension (`n_embd`)**: 64
- **Attention Heads (`n_head`)**: 2 (Head dimension = 32)
- **Context Window (`block_size`)**: 64 characters
- **Target Output Format**: Discrete home action tokens (e.g., `ON_FAN`, `OFF_LIGHT`, `ON_AC`)

### Pipeline Directory Structure

```text
Hand Model (Transformer)/
├── data/
│   ├── train.bin          # Tokenized binary training split (uint16 memmap)
│   └── val.bin            # Tokenized binary validation split (uint16 memmap)
├── training/
│   └── train.py           # Model training pipeline & checkpoint serializer
├── inference/
│   └── predict.py         # Standalone inference runner
├── checkpoints/
│   └── hand_model.pt      # Saved PyTorch model checkpoint (~500 KB)
├── assets/
│   └── Hand Model.png     # Stamp artwork postcard
├── requirements.txt
└── README.md
```

---

## 2. Dataset, Tokenization & Bias Properties

### Dataset Size & Composition
- **Total Samples**: 8,000 synthetic prompt-to-action pairs formatted as:
  ```text
  <Hindi Command> -> <ACTION>_<APPLIANCE>
  पंखा चालू करो -> ON_FAN
  बत्ती बंद करो -> OFF_LIGHT
  ```
- **Appliance Coverage**: 8 canonical devices (`पंखा`, `बत्ती`, `लाइट`, `एसी`, `टीवी`, `गीजर`, `कूलर`, `बल्ब`).
- **Action Balance**: Uniformly balanced 50% `ON` and 50% `OFF` commands.

### Character-Level Tokenizer
- **Mechanism**: Custom character-level vocabulary built from unique glyphs across all Devanagari characters, matras (diacritics), ASCII uppercase target action letters, punctuation, and special tokens (`<PAD>`, `<UNK>`, `\n`).
- **Vocabulary Size**: ~67 unique character IDs.
- **Why Character-Level**: Eliminates out-of-vocabulary tokenization issues for Indian languages and handles Hindi conjuncts and inflections without subword tokenizers (e.g., Byte-Pair Encoding).

### Biases & Known Limitations
- **Template Bias**: Synthetic dataset generated from fixed imperative phrases (`चालू करो`, `ऑन करो`, `चला दो`, `बंद करो`, `बुझा दो`).
- **Language Constraint**: Only understands Devanagari Hindi script. Does not support Latin script Hinglish or English utterances.
- **Negation Limitation**: Does not understand syntactic negation (e.g., `"पंखा मत चलाओ"` will trigger `ON_FAN` due to high keyword co-occurrence).
- **Single-Appliance Scope**: Cannot parse compound or multi-appliance sentences (e.g., `"पंखा और लाइट दोनों बंद करो"`).

---

## 3. Train-Test Split & Validation Strategy

### Split Ratio
- **Training Set (90%)**: 7,200 samples converted to flat 16-bit integer token IDs (`data/train.bin`).
- **Validation Set (10%)**: 800 samples converted to flat 16-bit integer token IDs (`data/val.bin`).

### Storage & Data Loading
- Follows the **nanoGPT** memory-mapping convention (`np.memmap` in `uint16` mode).
- Training batches are sampled randomly with replacement (`batch_size = 16`, `block_size = 64`) directly from disk without loading the full dataset into RAM.

### Evaluation Metrics
- **Objective Function**: Autoregressive Cross-Entropy Loss with PyTorch `nn.CrossEntropyLoss`.
- **Validation Checkpoints**: Evaluated every 100 training iterations across 5 validation batches (`eval_iters = 5`).
- **Stopping Criterion**: Fixed iteration schedule (1,500 steps) with AdamW optimizer (`lr = 1e-3`).

---

## 4. Inference Requirements & Benchmarks

### System & Dependency Requirements
- **Python**: 3.8 or higher.
- **Dependencies**: `torch >= 2.0.0`, `numpy >= 1.22.0`.
- **Hardware Footprint**: Standard CPU (runs comfortably on 1 CPU core or micro-devices like Raspberry Pi).
- **Memory Consumption**: < 100 MB RAM during active inference.
- **Storage**: ~500 KB for [checkpoints/hand_model.pt](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/Hand%20Model%20(Transformer)/checkpoints/hand_model.pt).

### Inference Latency
- **CPU Latency**: 8–15 ms per prediction (using greedy multinomial autoregressive generation with early stop at `\n`).
- **GPU Latency (CUDA)**: 2–4 ms per prediction.

---

## 5. How-To Guide

### Step 1: Train Model & Export Checkpoint
Run the training pipeline from the repository root:
```bash
python training/train.py
```
This script will:
1. Generate the synthetic Hindi dataset.
2. Tokenize and export `data/train.bin` and `data/val.bin`.
3. Train the Transformer for 1,500 iterations.
4. Serialize model weights, vocabulary mapping, and hyperparameters to `checkpoints/hand_model.pt`.

### Step 2: Run Standalone CLI Inference
Test prompt predictions against the saved checkpoint:
```bash
python inference/predict.py
```
To test custom prompts interactively in Python:
```python
from inference.predict import TransformerPredictor

predictor = TransformerPredictor()
action = predictor.predict("पंखा चालू करो")
print(action)  # Output: ON_FAN
```

### Step 3: Run with AI Models Hub REST Server
Start the unified backend server from the workspace root:
```bash
python server.py
```
Send an HTTP POST request to `/api/predict`:
```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"model_id": "hand-model-home", "prompt": "गीजर ऑन करो"}'
```

### Step 4: Adding New Appliances or Custom Actions
1. Open [training/train.py](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/Hand%20Model%20(Transformer)/training/train.py).
2. Add your new device to `appliances_map`:
   ```python
   appliances_map["हीटर"] = "HEATER"
   ```
3. Re-run `python training/train.py` to regenerate the token vocabulary and update `checkpoints/hand_model.pt`.

### Step 5: Troubleshooting
- **`FileNotFoundError: Checkpoint not found at .../checkpoints/hand_model.pt`**: Run `python training/train.py` first to generate the checkpoint.
- **Unseen Character Warnings**: Out-of-vocabulary characters are safely replaced with `<UNK>` without crashing inference.
