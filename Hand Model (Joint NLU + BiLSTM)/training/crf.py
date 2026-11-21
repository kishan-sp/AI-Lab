"""
Linear-Chain Conditional Random Field (CRF) in pure PyTorch.
Implements:
1. Exact Negative Log-Likelihood (NLL) Loss via Forward Algorithm (Log-Sum-Exp).
2. Globally Optimal Sequence Decoding via Viterbi Algorithm.
Zero external dependencies.
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional


class CRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags

        # transitions[i, j] is score of transitioning FROM tag j TO tag i
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        reduction: str = "mean"
    ) -> torch.Tensor:
        """
        Computes the negative log-likelihood loss for target tags.
        emissions: (batch_size, seq_len, num_tags)
        tags: (batch_size, seq_len)
        mask: (batch_size, seq_len) uint8 or bool
        """
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.bool)
        else:
            mask = mask.bool()

        # log_denominator = log(sum_{all y} exp(score(x, y)))
        forward_score = self._compute_forward_score(emissions, mask)
        # log_numerator = score(x, gold_tags)
        gold_score = self._compute_gold_score(emissions, tags, mask)

        nll = forward_score - gold_score

        if reduction == "mean":
            return nll.mean()
        elif reduction == "sum":
            return nll.sum()
        return nll

    def _compute_gold_score(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions[tags[:, 0]]
        score += emissions[torch.arange(batch_size), 0, tags[:, 0]]

        for i in range(1, seq_len):
            curr_mask = mask[:, i]
            # transition from tag[i-1] to tag[i]
            trans_score = self.transitions[tags[:, i], tags[:, i - 1]]
            emission_score = emissions[torch.arange(batch_size), i, tags[:, i]]
            step_score = trans_score + emission_score
            score = score + step_score * curr_mask.float()

        # Add end transition for the last valid token in each sequence
        last_valid_indices = mask.sum(dim=1).long() - 1
        last_tags = tags[torch.arange(batch_size), last_valid_indices]
        score += self.end_transitions[last_tags]
        return score

    def _compute_forward_score(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len, num_tags = emissions.shape

        # Initial forward alphas with start transitions
        alphas = self.start_transitions.view(1, num_tags) + emissions[:, 0]

        for i in range(1, seq_len):
            curr_mask = mask[:, i].view(batch_size, 1)
            # broadcast alphas: (batch, 1, num_tags)
            # transitions[to_tag, from_tag]: (num_tags, num_tags)
            # emissions: (batch, num_tags, 1)
            emit = emissions[:, i].view(batch_size, num_tags, 1)
            # score: (batch, to_tag, from_tag)
            scores = alphas.view(batch_size, 1, num_tags) + self.transitions.view(1, num_tags, num_tags) + emit
            new_alphas = torch.logsumexp(scores, dim=2)
            alphas = torch.where(curr_mask, new_alphas, alphas)

        # Add end transitions and take final logsumexp
        final_scores = alphas + self.end_transitions.view(1, num_tags)
        return torch.logsumexp(final_scores, dim=1)

    def decode(
        self,
        emissions: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> List[List[int]]:
        """
        Viterbi decoding to find the optimal sequence of tags.
        Returns: list of tag sequences for each item in the batch.
        """
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)
        else:
            mask = mask.bool()

        batch_size, seq_len, num_tags = emissions.shape
        viterbi = self.start_transitions.view(1, num_tags) + emissions[:, 0]
        backpointers = []

        for i in range(1, seq_len):
            curr_mask = mask[:, i].view(batch_size, 1)
            emit = emissions[:, i].view(batch_size, num_tags, 1)
            scores = viterbi.view(batch_size, 1, num_tags) + self.transitions.view(1, num_tags, num_tags) + emit
            max_scores, best_tags = torch.max(scores, dim=2)

            viterbi = torch.where(curr_mask, max_scores, viterbi)
            backpointers.append(best_tags)

        # Add end transitions
        terminal_scores = viterbi + self.end_transitions.view(1, num_tags)
        best_last_tags = torch.argmax(terminal_scores, dim=1).tolist()

        # Backtrack best path
        best_paths = []
        seq_lengths = mask.sum(dim=1).long().tolist()

        for b in range(batch_size):
            length = seq_lengths[b]
            best_tag = best_last_tags[b]
            path = [best_tag]

            for i in range(length - 2, -1, -1):
                best_tag = backpointers[i][b, best_tag].item()
                path.append(best_tag)

            path.reverse()
            best_paths.append(path)

        return best_paths

