"""
Inference engine for Joint Intent & Device BIO Classifier (BiLSTM-CRF).
Loads exported weights, tokenizes inputs, decodes BIO slots via Viterbi, and produces structured NLU payloads.
"""

import os
import sys
import json
import re
import time
import torch
from typing import Dict, Any, List, Optional

# Add training directory to sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.join(CURRENT_DIR, "..", "training")
if TRAINING_DIR not in sys.path:
    sys.path.insert(0, TRAINING_DIR)

from dataset import Vocabulary
from model import JointNLU_BiLSTM_CRF

# Canonical device mapping for downstream actuation
CANONICAL_DEVICES = {
    "fan": "FAN",
    "ceiling fan": "FAN",
    "pankha": "FAN",
    "पंखा": "FAN",

    "light": "LIGHT",
    "batti": "LIGHT",
    "bulb": "LIGHT",
    "smart bulb": "LIGHT",
    "बत्ती": "LIGHT",
    "लाइट": "LIGHT",
    "बल्ब": "LIGHT",
    "स्मार्ट बल्ब": "LIGHT",

    "ac": "AC",
    "air conditioner": "AC",
    "एसी": "AC",

    "tv": "TV",
    "television": "TV",
    "टीवी": "TV",

    "geyser": "GEYSER",
    "water heater": "GEYSER",
    "गीजर": "GEYSER",
    "पानी का हीटर": "GEYSER",

    "cooler": "COOLER",
    "air cooler": "COOLER",
    "कूलर": "COOLER"
}


class NLUPredictor:
    def __init__(self, export_dir: Optional[str] = None):
        if export_dir is None:
            export_dir = os.path.join(CURRENT_DIR, "..", "export")

        self.export_dir = export_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_path = os.path.join(export_dir, "model.pt")
        vocab_path = os.path.join(export_dir, "vocab.json")
        config_path = os.path.join(export_dir, "config.json")

        if not (os.path.exists(model_path) and os.path.exists(vocab_path) and os.path.exists(config_path)):
            raise FileNotFoundError(
                f"Trained artifacts not found in {export_dir}. "
                "Please run 'python train.py' first to train and export the model."
            )

        with open(vocab_path, "r", encoding="utf-8") as vf:
            vocab_data = json.load(vf)
            self.vocab = Vocabulary.from_dict(vocab_data)

        with open(config_path, "r", encoding="utf-8") as cf:
            self.config = json.load(cf)

        self.model = JointNLU_BiLSTM_CRF(**self.config).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def tokenize(self, text: str) -> List[str]:
        # Simple whitespace + punctuation tokenizer preserving Hindi / Devanagari and Latin words
        text = text.strip()
        tokens = re.findall(r"[\w\u0900-\u097F]+|[^\w\s]", text, re.UNICODE)
        return tokens

    def predict(self, text: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        raw_tokens = self.tokenize(text)
        if not raw_tokens:
            return {
                "text": text,
                "intent": "UNKNOWN",
                "intent_confidence": 0.0,
                "slots": [],
                "extracted_entities": [],
                "action": "NO_ACTION",
                "canonical_device": "UNKNOWN",
                "latency_ms": 0.0
            }

        token_ids = self.vocab.encode_tokens(raw_tokens)
        tokens_tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        mask = torch.ones((1, len(token_ids)), dtype=torch.bool, device=self.device)

        with torch.no_grad():
            outputs = self.model(tokens_tensor, mask)
            intent_logits = outputs["intent_logits"]
            intent_probs = torch.softmax(intent_logits, dim=-1)[0]
            intent_id = torch.argmax(intent_probs).item()
            intent_conf = round(intent_probs[intent_id].item(), 4)
            intent_name = self.vocab.idx2intent[intent_id]

            # Viterbi decoding
            decoded_tag_ids = self.model.decode_slots(outputs["emissions"], mask)[0]
            predicted_tags = [self.vocab.idx2tag[t] for t in decoded_tag_ids]

        # Extract entities from BIO tags
        extracted_entities = []
        current_entity_tokens = []
        current_type = None

        for token, tag in zip(raw_tokens, predicted_tags):
            if tag.startswith("B-"):
                if current_entity_tokens:
                    ent_text = " ".join(current_entity_tokens)
                    extracted_entities.append({
                        "entity": current_type,
                        "text": ent_text,
                        "canonical": CANONICAL_DEVICES.get(ent_text.lower(), "UNKNOWN")
                    })
                    current_entity_tokens = []
                current_type = tag[2:]
                current_entity_tokens.append(token)
            elif tag.startswith("I-") and current_type is not None:
                current_entity_tokens.append(token)
            else:
                if current_entity_tokens:
                    ent_text = " ".join(current_entity_tokens)
                    extracted_entities.append({
                        "entity": current_type,
                        "text": ent_text,
                        "canonical": CANONICAL_DEVICES.get(ent_text.lower(), "UNKNOWN")
                    })
                    current_entity_tokens = []
                current_type = None

        if current_entity_tokens:
            ent_text = " ".join(current_entity_tokens)
            extracted_entities.append({
                "entity": current_type,
                "text": ent_text,
                "canonical": CANONICAL_DEVICES.get(ent_text.lower(), "UNKNOWN")
            })

        # Determine canonical action
        canonical_dev = "UNKNOWN"
        for ent in extracted_entities:
            if ent["entity"] == "DEVICE" and ent["canonical"] != "UNKNOWN":
                canonical_dev = ent["canonical"]
                break

        action = "NO_ACTION"
        if intent_name == "TURN_ON" and canonical_dev != "UNKNOWN":
            action = f"ON_{canonical_dev}"
        elif intent_name == "TURN_OFF" and canonical_dev != "UNKNOWN":
            action = f"OFF_{canonical_dev}"

        latency = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "text": text,
            "intent": intent_name,
            "intent_confidence": intent_conf,
            "slots": [{"token": t, "tag": tag} for t, tag in zip(raw_tokens, predicted_tags)],
            "extracted_entities": extracted_entities,
            "canonical_device": canonical_dev,
            "action": action,
            "latency_ms": latency
        }


if __name__ == "__main__":
    try:
        predictor = NLUPredictor()
        test_queries = [
            "पंखा चालू करो",
            "एसी बंद कर दो",
            "fan chalu karo",
            "light band kar do",
            "turn on the smart bulb",
            "please turn off water heater",
            "aaj ka weather kaisa hai"
        ]
        print("\n=== Testing Joint BiLSTM-CRF Predictor ===\n")
        for q in test_queries:
            res = predictor.predict(q)
            print(f"Query:  {res['text']}")
            print(f"Intent: {res['intent']} ({res['intent_confidence']*100:.1f}%)")
            print(f"Device: {res['canonical_device']} | Action: {res['action']}")
            print(f"Slots:  {[(s['token'], s['tag']) for s in res['slots']]}")
            print(f"Time:   {res['latency_ms']}ms\n")
    except FileNotFoundError as e:
        print(e)

