"""
Inference runner for Hand Model (Transformer).
Loads 'hand_model.pt' checkpoint and generates actuation commands from Hindi prompts.
"""

import os
import torch
import torch.nn as nn
from torch.nn import functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ==============================================================================
# Model Architecture (nanoGPT character-level decoder)
# ==============================================================================

class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout=0.1):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1]**-0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, head_size, block_size, dropout=0.1):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)])
        self.proj = nn.Linear(head_size * n_head, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_embd, n_head, head_size, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd=64, n_head=2, n_layer=2, block_size=64, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def generate(self, idx, max_new_tokens, stop_token_id=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if stop_token_id is not None and idx_next.item() == stop_token_id:
                break
        return idx


class TransformerPredictor:
    def __init__(self, checkpoint_path: str = None):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if checkpoint_path is None:
            # Check default checkpoints directory
            default_path = os.path.join(current_dir, "..", "checkpoints", "hand_model.pt")
            fallback_path = os.path.join(current_dir, "..", "hand_model.pt")
            self.model_file = default_path if os.path.exists(default_path) else fallback_path
        else:
            self.model_file = checkpoint_path

        if not os.path.exists(self.model_file):
            raise FileNotFoundError(
                f"Checkpoint not found at {self.model_file}. Run 'python training/train.py' first."
            )

        ckpt = torch.load(self.model_file, map_location=device)
        self.char_to_id = ckpt['char_to_id']
        self.id_to_char = ckpt['id_to_char']
        self.newline_id = self.char_to_id.get('\n', None)

        self.model = GPTLanguageModel(
            vocab_size=ckpt['vocab_size'],
            n_embd=ckpt['n_embd'],
            n_head=ckpt['n_head'],
            n_layer=ckpt['n_layer'],
            block_size=ckpt['block_size']
        ).to(device)

        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()

    def encode(self, s: str):
        return [self.char_to_id.get(c, self.char_to_id.get('<UNK>', 0)) for c in s]

    def decode(self, ids):
        return ''.join([self.id_to_char.get(i, '') for i in ids])

    def predict(self, prompt: str) -> str:
        clean = prompt.strip()
        if not clean.endswith("->"):
            clean = f"{clean} ->"

        x = torch.tensor([self.encode(clean)], dtype=torch.long, device=device)
        y = self.model.generate(x, max_new_tokens=15, stop_token_id=self.newline_id)
        decoded = self.decode(y[0].tolist())
        prediction = decoded.split("->")[-1].strip().split("\n")[0]
        return prediction


if __name__ == "__main__":
    try:
        predictor = TransformerPredictor()
        test_prompts = [
            "पंखा चालू करो",
            "बत्ती बंद करो",
            "एसी चला दो",
            "गीजर ऑन करो"
        ]
        print("=== Testing Hand Model (Transformer) Checkpoint ===")
        for p in test_prompts:
            action = predictor.predict(p)
            print(f"Prompt: {p} -> Action: {action}")
    except FileNotFoundError as e:
        print(e)
