export type CardColor = 'yellow' | 'orange' | 'pink';

export type VisualizerType = 'appliances' | 'text';

export interface ModelDefinition {
  id: string;
  folderName: string;
  tag: string;
  title: string;
  headline: string;
  description: string;
  stat: {
    value: string;
    label: string;
  };
  color: CardColor;
  defaultLocale: 'hi-IN' | 'en-US';
  endpoint: string;
  visualizer: VisualizerType;
  samplePrompts: string[];
  illustrationType: 'hand-card' | 'balloon' | 'hand-snap';
  imageUrl?: string;
  downloadUrl?: string;
}

export type ApplianceKey = 'FAN' | 'LIGHT' | 'AC' | 'TV' | 'GEYSER' | 'COOLER' | 'BULB';

export interface ApplianceItem {
  id: ApplianceKey;
  nameHi: string;
  nameEn: string;
  state: boolean;
  type: 'fan' | 'light' | 'ac' | 'tv' | 'geyser' | 'cooler' | 'bulb';
}

export interface PredictionResult {
  model_id: string;
  prompt: string;
  raw_prediction: string;
  action: 'ON' | 'OFF' | 'UNKNOWN';
  appliance: ApplianceKey | 'UNKNOWN';
  latency_ms: number;
  engine?: string;
}

