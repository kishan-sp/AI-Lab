import { PredictionResult } from '../types';

const HEALTH_CHECK_TIMEOUT = 2500;

export async function checkBackendHealth(baseUrl = 'http://localhost:8000'): Promise<boolean> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), HEALTH_CHECK_TIMEOUT);

  try {
    const res = await fetch(`${baseUrl}/api/health`, {
      method: 'GET',
      signal: controller.signal
    });
    clearTimeout(timeoutId);
    return res.ok;
  } catch {
    clearTimeout(timeoutId);
    return false;
  }
}

export async function requestPrediction(
  endpoint: string,
  modelId: string,
  prompt: string
): Promise<PredictionResult> {
  const startTime = performance.now();
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model_id: modelId,
      prompt: prompt.trim()
    })
  });

  if (!res.ok) {
    const errBody = await res.text().catch(() => 'Unknown server error');
    throw new Error(`Inference error (${res.status}): ${errBody}`);
  }

  const data = await res.json();
  const latency = Math.round(performance.now() - startTime);

  return {
    model_id: data.model_id || modelId,
    prompt: data.prompt || prompt,
    raw_prediction: data.raw_prediction || '',
    action: data.action || 'UNKNOWN',
    appliance: data.appliance || 'UNKNOWN',
    latency_ms: data.latency_ms ?? latency,
    engine: data.engine
  };
}

