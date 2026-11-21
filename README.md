# AI Models Hub

<p align="center">
  <img src="Hand%20Model%20(Joint%20NLU%20+%20BiLSTM)/assets/architecture.svg" alt="Joint NLU Architecture" width="720"/>
</p>

<p align="center">
  <b>A production-grade monorepo for narrow Small Language Models (SLMs) and Edge NLU with bidirectional IoT actuation, speech recognition, and interactive retro-dashboard.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB.svg?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/React-18.x-61DAFB.svg?logo=react&logoColor=black" alt="React">
  <img src="https://img.shields.io/badge/TypeScript-5.x-3178C6.svg?logo=typescript&logoColor=white" alt="TypeScript">
  <img src="https://img.shields.io/badge/Vite-5.x-646CFF.svg?logo=vite&logoColor=white" alt="Vite">
  <img src="https://img.shields.io/badge/TailwindCSS-3.x-38B2AC.svg?logo=tailwind-css&logoColor=white" alt="TailwindCSS">
  <img src="https://img.shields.io/badge/Inference-Sub--5ms-success.svg" alt="Latency">
</p>

---

## 1. Project Overview

**AI Models Hub** is an open-source research and engineering repository showcasing targeted micro-architectures for smart-home IoT and command-and-control applications. Rather than deploying oversized multi-billion parameter foundation models for deterministic appliance actuation, this hub demonstrates that **specialized, sub-1M parameter architectures** deliver faster inference (< 5 ms), zero cloud latency, and 100% boundary safety on edge hardware (such as Raspberry Pi).

### Core Capabilities
- **Trilingual Joint NLU**: Simultaneous Intent Detection and Token-Level BIO Slot Extraction across **Devanagari Hindi**, **Latin-script Hinglish**, and **English**.
- **Zero Illegal Tag Transitions**: A pure PyTorch **Linear-Chain Conditional Random Field (CRF)** with Viterbi decoding that mathematically prevents orphaned `I-` tags and invalid entity boundaries.
- **Micro-Causal Transformer**: A nanoGPT-style character-level autoregressive decoder for generative Hindi actuation tokens.
- **Hardware Actuation Bridge**: Bidirectional electrical appliance state machine (Fan, Light, AC, TV, Geyser, Cooler, Smart Bulb) synchronized with model inferences.
- **Bold Retro Frontend**: React + Vite + Tailwind interface featuring single-card carousel navigation, punch-hole aesthetics, speech input (`hi-IN` / `en-US`), and live backend telemetry.

---

## 2. Model Deck & Comparative Benchmark Matrix

| Feature / Metric | [Model 01: Hand Model (Transformer)](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/Hand%20Model%20(Transformer)) | [Model 02: Joint NLU (BiLSTM-CRF)](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/Hand%20Model%20(Joint%20NLU%20+%20BiLSTM)) |
| :--- | :--- | :--- |
| **Paradigm** | Causal Autoregressive Language Modeling | Joint Intent Classification + BIO Sequence Tagging |
| **Encoder** | 2-Layer Causal Transformer Blocks (`n_head=2`, `n_embd=64`) | 2-Layer Bidirectional LSTM (`hidden_dim=128`, `embd_dim=128`) |
| **Output Head** | Autoregressive Linear Head (`vocab_size=67`) | Attention-Pooling Intent Head + Linear Emission CRF Head |
| **Trainable Parameters** | ~120K (~0.12M) | ~385K (~0.38M) |
| **Inference Latency (CPU)** | 8–15 ms | **3–5 ms (Deterministic)** |
| **BIO Sequence Validity** | Probabilistic (can hallucinate invalid syntax) | **100% Guaranteed Valid** (via Viterbi Dynamic Programming) |
| **Language Support** | Hindi (Devanagari script only) | **Trilingual** (Devanagari Hindi, Latin Hinglish, English) |
| **Memory Footprint** | < 100 MB RAM | < 150 MB RAM |
| **Pre-trained Weights** | [hand_model.pt](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/Hand%20Model%20(Transformer)/checkpoints/hand_model.pt) (~500 KB) | [model.pt](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/Hand%20Model%20(Joint%20NLU%20+%20BiLSTM)/export/model.pt) (~899 KB) |
| **Edge Export** | PyTorch Checkpoint | **PyTorch & ONNX Format** |

---

## 3. Monorepo Architecture

```text
AI Models/
├── Hand Model (Transformer)/           # Model 01: Character-level Causal Transformer
│   ├── data/                           # Tokenized binary arrays (train.bin, val.bin)
│   ├── training/                       # train.py (nanoGPT training pipeline)
│   ├── inference/                      # predict.py (standalone CLI inference)
│   ├── checkpoints/                    # hand_model.pt (pre-trained checkpoint)
│   ├── assets/                         # Visual assets & postcard illustration
│   └── README.md
│
├── Hand Model (Joint NLU + BiLSTM)/    # Model 02: Trilingual Joint BiLSTM-CRF
│   ├── data/                           # dataset.json, generate_dataset.py
│   ├── training/                       # train.py, model.py, crf.py, dataset.py
│   ├── inference/                      # predict.py, export_onnx.py
│   ├── export/                         # model.pt, vocab.json, config.json
│   ├── assets/                         # architecture.svg (system schematic)
│   └── README.md
│
├── frontend/                           # React + Vite + Tailwind CSS GUI
│   ├── src/
│   │   ├── components/                 # ModelCard, AppliancesGrid, CommandInput
│   │   ├── config/                     # models.config.ts (model registry)
│   │   └── App.tsx                     # Zero-scroll viewport dashboard
│   └── package.json
│
├── server.py                           # Unified REST bridge (FastAPI + fallback)
├── .gitignore                          # Clean repository ignore configuration
└── README.md
```

---

## 4. Quick Start

### 1. Start the Model REST Bridge
From the repository root:
```bash
python server.py
```
_Starts the inference server on `http://localhost:8000`. Uses FastAPI & Uvicorn if present, with automatic fallback to standard library HTTP server._

### 2. Start the Frontend
In a separate terminal:
```bash
cd frontend
npm install
npm run dev
```
_Open `http://localhost:5173` in your browser._

---

## 5. API Reference

### `POST /api/predict`
Executes real-time inference on the selected model and returns the parsed actuation command.

#### Request Payload:
```json
{
  "model_id": "intent-device-classifier",
  "prompt": "hall ka fan chalu kar do"
}
```

#### Response Payload (Model 02: BiLSTM-CRF):
```json
{
  "model_id": "intent-device-classifier",
  "prompt": "hall ka fan chalu kar do",
  "raw_prediction": "ON_FAN",
  "action": "ON",
  "appliance": "FAN",
  "latency_ms": 4.12,
  "engine": "Joint BiLSTM-CRF (99.8% conf)"
}
```

#### Response Payload (Model 01: Transformer):
```json
{
  "model_id": "hand-model-home",
  "prompt": "पंखा चालू करो",
  "raw_prediction": "ON_FAN",
  "action": "ON",
  "appliance": "FAN",
  "latency_ms": 9.40,
  "engine": "PyTorch Neural Checkpoint (hand_model.pt)"
}
```

---

## 6. Extending with Future Models

To plug a new model into the hub:
1. Create a dedicated folder: `Model Name/` with `training/`, `inference/`, and `export/`.
2. Register the model in [frontend/src/config/models.config.ts](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/frontend/src/config/models.config.ts):
   ```typescript
   {
     id: 'model-03-id',
     folderName: 'Model 03 Folder',
     tag: 'SLM 03',
     title: 'Voice Keyword Spotter',
     headline: 'Real-time audio wake-word detection',
     description: '1D-CNN wake-word model running at < 1ms on edge microcontrollers.',
     stat: { value: '45K', label: 'Parameters' },
     color: 'pink',
     defaultLocale: 'en-US',
     endpoint: 'http://localhost:8000/api/predict',
     visualizer: 'appliances',
     illustrationType: 'balloon',
     samplePrompts: ['Turn on light', 'Switch off TV']
   }
   ```
3. Add the prediction handler branch in [server.py](file:///c:/Users/K/Desktop/Kishan/Code/AI%20Models/server.py).

---

## 7. Citation

If you use or reference this project, architectures, or synthetic datasets in your work, please cite:

```bibtex
@misc{aimodelshub2026,
  author = {AI Models Team},
  title = {AI Models Hub: Targeted Small Language Models and Edge Joint NLU for IoT Automation},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/your-username/ai-models-hub}}
}
```
