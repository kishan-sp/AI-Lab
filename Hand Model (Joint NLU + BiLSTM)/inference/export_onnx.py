"""
Export script to convert Joint NLU BiLSTM encoder to ONNX format.
Enables low-latency deployment on edge devices, C++, WASM, and mobile.
"""

import os
import sys
import json
import torch
import torch.nn as nn

# Add training directory to sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.join(CURRENT_DIR, "..", "training")
if TRAINING_DIR not in sys.path:
    sys.path.insert(0, TRAINING_DIR)

from model import JointNLU_BiLSTM_CRF


class OnnxExportableWrapper(nn.Module):
    """
    Wraps the BiLSTM encoder and linear heads for static ONNX graph export.
    CRF Viterbi dynamic programming is executed via emission scores in runtime.
    """
    def __init__(self, model: JointNLU_BiLSTM_CRF):
        super().__init__()
        self.embedding = model.embedding
        self.bilstm = model.bilstm
        self.intent_pooler = model.intent_pooler
        self.intent_classifier = model.intent_classifier
        self.slot_emission = model.slot_emission

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor):
        embedded = self.embedding(tokens)
        bilstm_out, _ = self.bilstm(embedded)

        intent_repr = self.intent_pooler(bilstm_out, mask)
        intent_logits = self.intent_classifier(intent_repr)
        emissions = self.slot_emission(bilstm_out)

        return intent_logits, emissions


def export_to_onnx():
    export_dir = os.path.join(CURRENT_DIR, "..", "export")
    config_path = os.path.join(export_dir, "config.json")
    weights_path = os.path.join(export_dir, "model.pt")
    onnx_output_path = os.path.join(export_dir, "model.onnx")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Missing {weights_path}. Train model first with train.py")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    model = JointNLU_BiLSTM_CRF(**config)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()

    wrapper = OnnxExportableWrapper(model)
    wrapper.eval()

    dummy_tokens = torch.randint(0, config["vocab_size"], (1, 6), dtype=torch.long)
    dummy_mask = torch.ones((1, 6), dtype=torch.bool)

    torch.onnx.export(
        wrapper,
        (dummy_tokens, dummy_mask),
        onnx_output_path,
        export_params=True,
        opset_version=14,
        input_names=["tokens", "mask"],
        output_names=["intent_logits", "slot_emissions"],
        dynamic_axes={
            "tokens": {0: "batch_size", 1: "sequence_length"},
            "mask": {0: "batch_size", 1: "sequence_length"},
            "intent_logits": {0: "batch_size"},
            "slot_emissions": {0: "batch_size", 1: "sequence_length"}
        }
    )

    print(f"ONNX model successfully exported to: {onnx_output_path}")


if __name__ == "__main__":
    export_to_onnx()

