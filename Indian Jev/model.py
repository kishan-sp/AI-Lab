"""Step 3a: Parallel-head Gemma 4 architecture and KL + Brier calibration loss."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModel, BitsAndBytesConfig

from schema import QueryType

DEFAULT_BACKBONE = "unsloth/gemma-3-1b-it"
NUM_QUERY_TYPES = len(QueryType)


class IndianJevModel(nn.Module):
    """System One model: Gemma 4 backbone (no lm_head) + 3 parallel decision heads."""

    def __init__(
        self,
        model_id: str = DEFAULT_BACKBONE,
        use_4bit: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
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

        # AutoModel loads the transformer body without lm_head (0 text generation).
        backbone = AutoModel.from_pretrained(
            model_id,
            quantization_config=quant_config,
            device_map="auto" if use_4bit else None,
            dtype=compute_dtype if use_4bit else torch.float32,
        )
        if use_4bit:
            backbone = prepare_model_for_kbit_training(backbone)

        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        self.backbone = get_peft_model(backbone, lora_cfg)

        hidden_size = getattr(self.backbone.config, "hidden_size", None)
        if hidden_size is None and hasattr(self.backbone.config, "text_config"):
            hidden_size = self.backbone.config.text_config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.needs_rag_head = nn.Linear(hidden_size, 2)
        self.query_type_head = nn.Linear(hidden_size, NUM_QUERY_TYPES)
        self.confidence_head = nn.Linear(hidden_size, 1)

        # Learned post-training in Step 4 (Temperature Scaling)
        self.register_buffer("temp_needs_rag", torch.tensor(1.0))
        self.register_buffer("temp_query_type", torch.tensor(1.0))

    @staticmethod
    def _pool_last_token(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Extract hidden state at the final non-padding token (works for left or right padding)."""
        positions = torch.arange(attention_mask.size(1), device=attention_mask.device)
        last_idx = (attention_mask * positions).argmax(dim=1)
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[batch_idx, last_idx]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        apply_temperature: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run one forward pass and return parallel logits/scores for all 3 heads."""
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._pool_last_token(outputs.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled.float())

        needs_rag_logits = self.needs_rag_head(pooled)
        query_type_logits = self.query_type_head(pooled)
        confidence_score = torch.sigmoid(self.confidence_head(pooled)).squeeze(-1)

        if apply_temperature:
            needs_rag_logits = needs_rag_logits / self.temp_needs_rag
            query_type_logits = query_type_logits / self.temp_query_type

        return {
            "needs_rag_logits": needs_rag_logits,
            "query_type_logits": query_type_logits,
            "confidence_score": confidence_score,
        }


def _soft_dist_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    brier_weight: float = 0.5,
) -> torch.Tensor:
    """Combined KL-Divergence + Brier Score against soft teacher probabilities."""
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    kl = F.kl_div(log_probs, target_probs, reduction="batchmean")
    brier = torch.mean(torch.sum((probs - target_probs) ** 2, dim=-1))
    return kl + brier_weight * brier


def compute_calibration_loss(
    outputs: Dict[str, torch.Tensor],
    target_needs_rag: torch.Tensor,
    target_query_type: torch.Tensor,
    target_confidence: torch.Tensor,
    brier_weight: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute total multi-head loss (KL + Brier for distributions, MSE for confidence)."""
    loss_rag = _soft_dist_loss(outputs["needs_rag_logits"], target_needs_rag, brier_weight)
    loss_qtype = _soft_dist_loss(outputs["query_type_logits"], target_query_type, brier_weight)
    loss_conf = F.mse_loss(outputs["confidence_score"], target_confidence)

    total = loss_rag + loss_qtype + 0.5 * loss_conf
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_rag": float(loss_rag.detach().item()),
        "loss_qtype": float(loss_qtype.detach().item()),
        "loss_conf": float(loss_conf.detach().item()),
    }
    return total, metrics

