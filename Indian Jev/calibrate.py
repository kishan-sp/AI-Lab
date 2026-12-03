"""Step 4: Post-training Temperature Scaling calibration and ECE evaluation."""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

from model import IndianJevModel, NUM_QUERY_TYPES
from train import RAGGateDataset, make_collate_fn, move_heads_to_device


def load_trained_model(ckpt_dir: Path, use_4bit: bool = True) -> Tuple[IndianJevModel, str]:
    """Load saved LoRA adapter and parallel decision heads from checkpoint."""
    heads_state = torch.load(ckpt_dir / "heads.pt", map_location="cpu")
    model_id: str = heads_state["model_id"]

    # Build shell without re-initializing fresh LoRA weights
    wrapper = nn.Module.__new__(IndianJevModel)
    nn.Module.__init__(wrapper)

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    quant_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        if use_4bit
        else None
    )
    base = AutoModel.from_pretrained(
        model_id,
        quantization_config=quant_config,
        device_map="auto" if use_4bit else None,
        dtype=compute_dtype if use_4bit else torch.float32,
    )
    wrapper.backbone = PeftModel.from_pretrained(base, ckpt_dir / "backbone_lora")

    hidden_size = getattr(wrapper.backbone.config, "hidden_size", None)
    if hidden_size is None and hasattr(wrapper.backbone.config, "text_config"):
        hidden_size = wrapper.backbone.config.text_config.hidden_size

    wrapper.dropout = nn.Dropout(0.0)
    wrapper.needs_rag_head = nn.Linear(hidden_size, 2)
    wrapper.query_type_head = nn.Linear(hidden_size, NUM_QUERY_TYPES)
    wrapper.confidence_head = nn.Linear(hidden_size, 1)

    wrapper.needs_rag_head.load_state_dict(heads_state["needs_rag_head"])
    wrapper.query_type_head.load_state_dict(heads_state["query_type_head"])
    wrapper.confidence_head.load_state_dict(heads_state["confidence_head"])
    wrapper.register_buffer("temp_needs_rag", heads_state["temp_needs_rag"].clone())
    wrapper.register_buffer("temp_query_type", heads_state["temp_query_type"].clone())

    # Bind helper methods from IndianJevModel
    wrapper._pool_last_token = IndianJevModel._pool_last_token
    wrapper.forward = IndianJevModel.forward.__get__(wrapper, IndianJevModel)
    return wrapper, model_id


@torch.no_grad()
def collect_logits(
    model: IndianJevModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Run one pass over a dataset split to collect raw logits and targets."""
    model.eval()
    rag_logits, qtype_logits = [], []
    rag_targets, qtype_targets = [], []

    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            apply_temperature=False,
        )
        rag_logits.append(out["needs_rag_logits"].cpu())
        qtype_logits.append(out["query_type_logits"].cpu())
        rag_targets.append(batch["target_needs_rag"])
        qtype_targets.append(batch["target_query_type"])

    return {
        "rag_logits": torch.cat(rag_logits),
        "qtype_logits": torch.cat(qtype_logits),
        "rag_targets": torch.cat(rag_targets),
        "qtype_targets": torch.cat(qtype_targets),
    }


def fit_temperature(logits: torch.Tensor, target_probs: torch.Tensor) -> float:
    """Find scalar T > 0.05 minimizing KL-Divergence on calibration logits."""
    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.clamp(torch.exp(log_temp), min=0.05, max=10.0)
        loss = F.kl_div(F.log_softmax(logits / temp, dim=-1), target_probs, reduction="batchmean")
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.clamp(torch.exp(log_temp), min=0.05, max=10.0).item())


def compute_ece(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) comparing confidence vs. empirical accuracy."""
    confidences, preds = probs.max(dim=-1)
    true_labels = targets.argmax(dim=-1)
    accuracies = (preds == true_labels).float()

    ece = 0.0
    bin_edges = torch.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            ece += (mask.float().mean().item()) * abs(
                accuracies[mask].mean().item() - confidences[mask].mean().item()
            )
    return ece


def report_metrics(name: str, logits: torch.Tensor, targets: torch.Tensor, temp: float) -> None:
    """Print KL-Div, Brier Score, ECE, and Accuracy for a head."""
    probs = torch.softmax(logits / temp, dim=-1)
    kl = F.kl_div(torch.log(probs.clamp_min(1e-8)), targets, reduction="batchmean").item()
    brier = torch.mean(torch.sum((probs - targets) ** 2, dim=-1)).item()
    ece = compute_ece(probs, targets)
    acc = (probs.argmax(-1) == targets.argmax(-1)).float().mean().item()
    print(f"  {name} (T={temp:.3f}) -> acc={acc:.2%} | kl={kl:.4f} | brier={brier:.4f} | ece={ece:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Indian Jev via Temperature Scaling.")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/indian_jev"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_id = load_trained_model(args.ckpt_dir, use_4bit=not args.no_4bit)
    move_heads_to_device(model, device)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    collate = make_collate_fn(tokenizer, args.max_length)

    cal_loader = DataLoader(RAGGateDataset(args.data_dir / "cal_val.jsonl"), batch_size=args.batch_size, collate_fn=collate)
    test_loader = DataLoader(RAGGateDataset(args.data_dir / "test.jsonl"), batch_size=args.batch_size, collate_fn=collate)

    cal_data = collect_logits(model, cal_loader, device)
    t_rag = fit_temperature(cal_data["rag_logits"], cal_data["rag_targets"])
    t_qtype = fit_temperature(cal_data["qtype_logits"], cal_data["qtype_targets"])

    test_data = collect_logits(model, test_loader, device)
    print("\n--- Test Set Before Calibration ---")
    report_metrics("needs_rag", test_data["rag_logits"], test_data["rag_targets"], 1.0)
    report_metrics("query_type", test_data["qtype_logits"], test_data["qtype_targets"], 1.0)

    print("\n--- Test Set After Calibration ---")
    report_metrics("needs_rag", test_data["rag_logits"], test_data["rag_targets"], t_rag)
    report_metrics("query_type", test_data["qtype_logits"], test_data["qtype_targets"], t_qtype)

    heads_path = args.ckpt_dir / "heads.pt"
    heads_state = torch.load(heads_path, map_location="cpu")
    heads_state["temp_needs_rag"] = torch.tensor(t_rag)
    heads_state["temp_query_type"] = torch.tensor(t_qtype)
    torch.save(heads_state, heads_path)
    print(f"\n[saved] Updated temperatures in {heads_path}")


if __name__ == "__main__":
    main()

