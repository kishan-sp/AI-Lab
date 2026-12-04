"""Step 5b: Merge LoRA, export Indian Jev to ONNX, and quantize to INT8 for CPU/edge."""

import argparse
import gc
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

from model import NUM_QUERY_TYPES


class OnnxExportWrapper(nn.Module):
    """Self-contained ONNX graph: merged Gemma backbone + calibrated parallel heads."""

    def __init__(self, ckpt_dir: Path) -> None:
        super().__init__()
        heads_state = torch.load(ckpt_dir / "heads.pt", map_location="cpu")
        self.model_id: str = heads_state["model_id"]

        base = AutoModel.from_pretrained(self.model_id, dtype=torch.float32)
        peft_model = PeftModel.from_pretrained(base, ckpt_dir / "backbone_lora")
        self.backbone = peft_model.merge_and_unload()

        hidden_size = getattr(self.backbone.config, "hidden_size", None)
        if hidden_size is None and hasattr(self.backbone.config, "text_config"):
            hidden_size = self.backbone.config.text_config.hidden_size

        self.needs_rag_head = nn.Linear(hidden_size, 2)
        self.query_type_head = nn.Linear(hidden_size, NUM_QUERY_TYPES)
        self.confidence_head = nn.Linear(hidden_size, 1)

        self.needs_rag_head.load_state_dict(heads_state["needs_rag_head"])
        self.query_type_head.load_state_dict(heads_state["query_type_head"])
        self.confidence_head.load_state_dict(heads_state["confidence_head"])

        self.register_buffer("temp_needs_rag", heads_state["temp_needs_rag"].float())
        self.register_buffer("temp_query_type", heads_state["temp_query_type"].float())

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        positions = torch.arange(attention_mask.size(1), device=attention_mask.device)
        last_idx = (attention_mask * positions).argmax(dim=1)
        batch_idx = torch.arange(out.last_hidden_state.size(0), device=out.last_hidden_state.device)
        pooled = out.last_hidden_state[batch_idx, last_idx].float()

        rag_logits = self.needs_rag_head(pooled) / self.temp_needs_rag
        qtype_logits = self.query_type_head(pooled) / self.temp_query_type
        confidence = torch.sigmoid(self.confidence_head(pooled)).squeeze(-1)
        return rag_logits, qtype_logits, confidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Indian Jev to ONNX INT8.")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/indian_jev"))
    parser.add_argument("--out-dir", type=Path, default=Path("exports/indian_jev_onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wrapper = OnnxExportWrapper(args.ckpt_dir)
    wrapper.eval()

    tokenizer = AutoTokenizer.from_pretrained(wrapper.model_id)
    tokenizer.save_pretrained(args.out_dir)

    dummy_ids = torch.ones((1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)
    fp32_path = args.out_dir / "indian_jev.onnx"
    int8_path = args.out_dir / "indian_jev_int8.onnx"

    print(f"[1/2] Exporting FP32 ONNX -> {fp32_path}")
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["needs_rag_logits", "query_type_logits", "confidence_score"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "needs_rag_logits": {0: "batch_size"},
            "query_type_logits": {0: "batch_size"},
            "confidence_score": {0: "batch_size"},
        },
        opset_version=args.opset,
    )

    # Free the ~4GB PyTorch model from RAM before loading the ONNX graph for quantization
    del wrapper
    gc.collect()

    print(f"[2/2] Quantizing to INT8 -> {int8_path}")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    print(f"[done] Self-contained ONNX INT8 model saved in {args.out_dir}")


if __name__ == "__main__":
    main()

