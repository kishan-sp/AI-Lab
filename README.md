# AI Models Hub

A minimal, bold, and colorful global frontend supporting current and future AI models with real-time appliance actuation, speech input, and REST inference.

## Quick Start

### 1. Start the Model Backend

```bash
python server.py
```

_Runs on `http://localhost:8000`. Supports FastAPI/Uvicorn if installed, with built-in standard library fallback._

### 2. Start the Frontend

```bash
cd frontend
npm run dev
```

_Open `http://localhost:5173` in your browser._

---

## Features

- **Bold Model Cards**: Color-coded cards (Yellow `#F5C738`, Coral `#FA4D28`, Pink `#F4A4C8`) with custom vector illustrations, model metrics, and active selection state.
- **Electrical Appliances Grid**: Real-time bidirectional control (Model-driven + direct click-to-toggle) for:
  - Fan (`पंखा`)
  - Light (`बत्ती` / `लाइट`)
  - AC (`एसी`)
  - TV (`टीवी`)
  - Geyser (`गीजर`)
  - Cooler (`कूलर`)
  - Bulb (`बल्ब`)
- **Speech & Text Testing Console**:
  - Native browser Web Speech API (`hi-IN` with `en-US` toggle).
  - Quick prompt triggers for instant testing.
  - Latency and prediction readout (`ON_FAN`, `OFF_LIGHT`, etc.).
- **Live Connection Watcher**: Real-time status indicator for backend availability with retry button.

---

## Adding Future Models

To register a new model, open `frontend/src/config/models.config.ts` and add an entry to `REGISTERED_MODELS`:

```typescript
{
  id: 'your-model-id',
  folderName: 'Your Model Folder',
  tag: 'SLM 04',
  title: 'Model Title',
  headline: 'Model Headline',
  description: 'Functional description of the model.',
  stat: { value: '2.5M', label: 'Parameters' },
  color: 'yellow', // 'yellow' | 'orange' | 'pink'
  defaultLocale: 'en-US',
  endpoint: 'http://localhost:8000/api/predict',
  visualizer: 'text', // 'appliances' | 'text'
  illustrationType: 'balloon', // 'hand-card' | 'balloon' | 'hand-snap'
  samplePrompts: ['Sample command 1', 'Sample command 2']
}
```
