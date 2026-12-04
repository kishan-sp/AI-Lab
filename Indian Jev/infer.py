"""Step 5: Local inference runtime for Indian Jev (returns strict RAGGateDecision)."""

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from calibrate import load_trained_model
from schema import (
    ChoiceOutput,
    KBMetadata,
    Message,
    NoulOutput,
    QueryType,
    RAGGateDecision,
    RAGGateInput,
    format_state_prompt,
)
from train import move_heads_to_device


class IndianJevRouter:
    """Single-pass System One router for RAG invocation."""

    def __init__(self, ckpt_dir: Path, use_4bit: bool = False, int8_cpu: bool = False) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() and not int8_cpu else "cpu")
        self.model, model_id = load_trained_model(ckpt_dir, use_4bit=use_4bit)
        move_heads_to_device(self.model, self.device)
        if not use_4bit:
            self.model.backbone.to(self.device)
        self.model.eval()

        if int8_cpu and not use_4bit:
            self.model.backbone = self.model.backbone.merge_and_unload()
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.no_grad()
    def decide(self, gate_input: RAGGateInput, max_length: int = 2048) -> tuple[RAGGateDecision, float]:
        """Run one calibrated forward pass and return (RAGGateDecision, latency_ms)."""
        prompt = format_state_prompt(gate_input)
        enc = self.tokenizer(
            prompt,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        t0 = time.perf_counter()
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, apply_temperature=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        rag_probs = torch.softmax(out["needs_rag_logits"][0], dim=-1)
        p_yes = float(rag_probs[1].item())

        qtype_probs_tensor = torch.softmax(out["query_type_logits"][0], dim=-1)
        qtype_list = list(QueryType)
        qtype_probs = {qt: round(float(qtype_probs_tensor[i].item()), 4) for i, qt in enumerate(qtype_list)}
        best_qtype = qtype_list[int(qtype_probs_tensor.argmax().item())]

        decision = RAGGateDecision(
            needs_rag=NoulOutput(value=p_yes >= 0.5, prob=round(p_yes, 4)),
            query_type=ChoiceOutput(value=best_qtype, probs=qtype_probs),
            confidence_score=round(float(out["confidence_score"][0].item()), 4),
        )
        return decision, latency_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Indian Jev RAG gate inference.")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/indian_jev"))
    parser.add_argument("--use-4bit", action="store_true", help="Use 4-bit on GPU")
    parser.add_argument("--int8", action="store_true", help="Quantize to INT8 in RAM for CPU")
    args = parser.parse_args()

    router = IndianJevRouter(args.ckpt_dir, use_4bit=args.use_4bit, int8_cpu=args.int8)
    sample = RAGGateInput(
        kb_metadata=KBMetadata(
            kb_name="FinPay India Support",
            description="UPI limits, KYC rules, merchant settlement timelines, and refund policies.",
            domains=["fintech", "upi", "kyc"],
            has_docs=True,
        ),
        history_summary="User asked about daily UPI limits.",
        recent_messages=[
            Message(role="user", content="Mera daily UPI limit kitna hai?"),
            Message(role="assistant", content="Standard limit ₹1 lakh per day hota hai."),
        ],
        current_query="Bhai mera 2 din pehle wala refund abhi tak nahi aaya, kab tak aayega?",
    )

    decision, latency_ms = router.decide(sample)
    print(f"Latency: {latency_ms:.1f} ms")
    print(decision.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

