import { ModelDefinition, ApplianceItem } from '../types';

export const INITIAL_APPLIANCES: ApplianceItem[] = [
  { id: 'FAN', nameHi: 'पंखा', nameEn: 'Fan', state: false, type: 'fan' },
  { id: 'LIGHT', nameHi: 'बत्ती / लाइट', nameEn: 'Light', state: false, type: 'light' },
  { id: 'AC', nameHi: 'एसी', nameEn: 'Air Conditioner', state: false, type: 'ac' },
  { id: 'TV', nameHi: 'टीवी', nameEn: 'Television', state: false, type: 'tv' },
  { id: 'GEYSER', nameHi: 'गीजर', nameEn: 'Geyser', state: false, type: 'geyser' },
  { id: 'COOLER', nameHi: 'कूलर', nameEn: 'Air Cooler', state: false, type: 'cooler' },
  { id: 'BULB', nameHi: 'बल्ब', nameEn: 'Smart Bulb', state: false, type: 'bulb' },
];

export const REGISTERED_MODELS: ModelDefinition[] = [
  {
    id: 'hand-model-home',
    folderName: 'Hand Model (Transformer)',
    tag: '01',
    title: 'Hand Model (Transformer)',
    headline: 'Hand Model (Transformer)',
    description: 'A helping hand model which understands which appliances to operate using character-level causal generation.',
    stat: {
      value: '1.2M',
      label: 'Parameters'
    },
    color: 'yellow',
    defaultLocale: 'hi-IN',
    endpoint: 'http://localhost:8000/api/predict',
    visualizer: 'appliances',
    illustrationType: 'hand-card',
    imageUrl: '/models/hand-model.png',
    samplePrompts: [
      'पंखा चालू करो',
      'बत्ती बंद करो',
      'एसी चला दो',
      'लाइट ऑफ करो',
      'गीजर ऑन करो',
      'कूलर बंद करो',
      'बल्ब चालू करो'
    ]
  },
  {
    id: 'intent-device-classifier',
    folderName: 'Hand Model (Joint NLU + BiLSTM)',
    tag: '02',
    title: 'Hand Model (Joint NLU + BiLSTM)',
    headline: 'Hand Model (Joint NLU + BiLSTM)',
    description: 'Joint NLU classifier extracting intent and BIO device tags across Hindi, Hinglish, and English with zero illegal transitions.',
    stat: {
      value: '185K',
      label: 'Parameters'
    },
    color: 'orange',
    defaultLocale: 'en-US',
    endpoint: 'http://localhost:8000/api/predict',
    visualizer: 'appliances',
    illustrationType: 'balloon',
    samplePrompts: [
      'fan chalu karo',
      'पंखा बंद करो',
      'turn on the smart bulb',
      'ac off kar do',
      'switch on water heater',
      'टीवी चालू करो'
    ]
  },
  {
    id: 'energy-optimizer-slm',
    folderName: 'Energy Optimizer SLM',
    tag: '03',
    title: 'Power Grid Optimizer',
    headline: 'Optimizer',
    description: 'Policy model dynamically balancing thermal and motor appliance usage against peak tariffs.',
    stat: {
      value: '850K',
      label: 'Parameters'
    },
    color: 'pink',
    defaultLocale: 'en-US',
    endpoint: 'http://localhost:8000/api/predict',
    visualizer: 'text',
    illustrationType: 'hand-snap',
    samplePrompts: [
      'Optimize peak tariff load',
      'Schedule geyser cut-off'
    ]
  }
];

