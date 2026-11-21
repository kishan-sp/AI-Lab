"""
Joint NLU Model with BiLSTM Encoder, Attention Pooling for Intent, and CRF for BIO Slots.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
from crf import CRF


class IntentAttentionPooling(nn.Module):
    """
    Computes a learned attention weight over non-padded token hidden states
    to build an expressive sentence representation for intent classification.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # hidden_states: (batch_size, seq_len, hidden_dim)
        # mask: (batch_size, seq_len)
        scores = self.attn(hidden_states).squeeze(-1)  # (batch_size, seq_len)
        scores = scores.masked_fill(~mask, -1e9)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (batch_size, seq_len, 1)
        pooled = (hidden_states * weights).sum(dim=1)  # (batch_size, hidden_dim)
        return pooled


class JointNLU_BiLSTM_CRF(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_intents: int,
        num_tags: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        pad_idx: int = 0
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)

        # 2-layer Bidirectional LSTM
        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Intent classification branch
        self.intent_pooler = IntentAttentionPooling(hidden_dim)
        self.intent_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_intents)
        )
        self.intent_criterion = nn.CrossEntropyLoss()

        # Slot filling branch (Linear Emission + CRF)
        self.slot_emission = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_tags)
        )
        self.crf = CRF(num_tags)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        intents: Optional[torch.Tensor] = None,
        tags: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """
        tokens: (batch_size, seq_len)
        mask: (batch_size, seq_len)
        intents: (batch_size,) optional
        tags: (batch_size, seq_len) optional
        """
        # Embed and encode
        embedded = self.dropout(self.embedding(tokens))
        bilstm_out, _ = self.bilstm(embedded)  # (batch_size, seq_len, hidden_dim)

        # 1. Intent Head
        intent_repr = self.intent_pooler(bilstm_out, mask)
        intent_logits = self.intent_classifier(intent_repr)  # (batch_size, num_intents)

        # 2. Slot Head
        emissions = self.slot_emission(bilstm_out)  # (batch_size, seq_len, num_tags)

        outputs = {
            "intent_logits": intent_logits,
            "emissions": emissions
        }

        # If training labels provided, compute joint loss
        if intents is not None and tags is not None:
            intent_loss = self.intent_criterion(intent_logits, intents)
            slot_loss = self.crf(emissions, tags, mask=mask)
            total_loss = intent_loss + slot_loss
            outputs["loss"] = total_loss
            outputs["intent_loss"] = intent_loss
            outputs["slot_loss"] = slot_loss

        return outputs

    def decode_slots(self, emissions: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
        """
        Viterbi decoding for optimal BIO sequences respecting transition constraints.
        """
        return self.crf.decode(emissions, mask=mask)

