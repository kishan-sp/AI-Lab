"""Step 3b: Colab T4 training loop for Indian Jev (LoRA + parallel decision heads)."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from model import DEFAULT_BACKBONE, IndianJevModel, compute_calibration_loss
from schema import QueryType


class RAGGateDataset(Dataset):
    """Loads JSONL records produced by generate_dataset.py."""

    def __init__(self, path: Path) -> None:
        self.rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        label = row["label"]
        p_rag = float(label["needs_rag"]["prob"])
        qtype_probs = [float(label["query_type"]["probs"][qt.value]) for qt in QueryType]
        return {
            "prompt": row["prompt"],
            "target_needs_rag": [1.0 - p_rag, p_rag],
            "target_query_type": qtype_probs,
            "target_confidence": float(label["confidence_score"]),
        }


def make_collate_fn(tokenizer: AutoTokenizer, max_length: int):
    """Tokenize and pad a batch dynamically up to max_length."""

    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        prompts = [item["prompt"] for item in batch]
        enc = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "target_needs_rag": torch.tensor(
                [item["target_needs_rag"] for item in batch], dtype=torch.float32
            ),
            "target_query_type": torch.tensor(
                [item["target_query_type"] for item in batch], dtype=torch.float32
            ),
            "target_confidence": torch.tensor(
                [item["target_confidence"] for item in batch], dtype=torch.float32
            ),
        }

    return collate


def move_heads_to_device(model: IndianJevModel, device: torch.device) -> None:
    """Ensure linear heads and temperature buffers match the compute device."""
    model.needs_rag_head.to(device)
    model.query_type_head.to(device)
    model.confidence_head.to(device)
    model.temp_needs_rag = model.temp_needs_rag.to(device)
    model.temp_query_type = model.temp_query_type.to(device)


@torch.no_grad()
def evaluate(
    model: IndianJevModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Compute validation loss and top-1 accuracy for needs_rag and query_type."""
    model.eval()
    total_loss = 0.0
    rag_correct = 0
    qtype_correct = 0
    total_items = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        t_rag = batch["target_needs_rag"].to(device)
        t_qtype = batch["target_query_type"].to(device)
        t_conf = batch["target_confidence"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss, _ = compute_calibration_loss(outputs, t_rag, t_qtype, t_conf)

        bsz = input_ids.size(0)
        total_loss += loss.item() * bsz
        rag_correct += (outputs["needs_rag_logits"].argmax(-1) == t_rag.argmax(-1)).sum().item()
        qtype_correct += (outputs["query_type_logits"].argmax(-1) == t_qtype.argmax(-1)).sum().item()
        total_items += bsz

    return {
        "val_loss": total_loss / max(1, total_items),
        "rag_acc": rag_correct / max(1, total_items),
        "qtype_acc": qtype_correct / max(1, total_items),
    }


def save_checkpoint(model: IndianJevModel, model_id: str, out_dir: Path) -> None:
    """Save LoRA adapter weights and parallel decision heads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(out_dir / "backbone_lora")
    torch.save(
        {
            "model_id": model_id,
            "needs_rag_head": model.needs_rag_head.state_dict(),
            "query_type_head": model.query_type_head.state_dict(),
            "confidence_head": model.confidence_head.state_dict(),
            "temp_needs_rag": model.temp_needs_rag.cpu(),
            "temp_query_type": model.temp_query_type.cpu(),
        },
        out_dir / "heads.pt",
    )
    print(f"[saved] Checkpoint written to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Indian Jev on Colab T4 / GPU.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/indian_jev"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit QLoRA")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = RAGGateDataset(args.data_dir / "train.jsonl")
    val_ds = RAGGateDataset(args.data_dir / "cal_val.jsonl")
    collate = make_collate_fn(tokenizer, args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = IndianJevModel(model_id=args.model_id, use_4bit=not args.no_4bit)
    move_heads_to_device(model, device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
    )

    best_val_loss = float("inf")
    print(f"[start] Training on {device} | train={len(train_ds)} | val={len(val_ds)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            t_rag = batch["target_needs_rag"].to(device)
            t_qtype = batch["target_query_type"].to(device)
            t_conf = batch["target_confidence"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss, _ = compute_calibration_loss(outputs, t_rag, t_qtype, t_conf)
            (loss / args.grad_accum).backward()
            running_loss += loss.item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if step % 10 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch} step {step}/{len(train_loader)} | loss={loss.item():.4f}", flush=True)

        val_metrics = evaluate(model, val_loader, device)
        avg_train = running_loss / max(1, len(train_loader))
        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={avg_train:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"rag_acc={val_metrics['rag_acc']:.2%} | qtype_acc={val_metrics['qtype_acc']:.2%}"
        )

        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            save_checkpoint(model, args.model_id, args.out_dir)


if __name__ == "__main__":
    main()

