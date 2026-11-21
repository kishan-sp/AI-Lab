# -*- coding: utf-8 -*-
"""SLMs.ipynb

# Goals

1. Learn to build models from **scratch** and **transfer learning**.
2. Create a **System/Process/Pipeline** that would make it easier the next time model creation.

# Proof of Work

1. A model card, repo and full guide to inference it.
2. A custom postcard for the model, print and post it.

# Stage 1: A Narrow (1 - 10M) model from scratch

## Narrow Task that a model will perform

1. Understand Hindi
2. Turn on/off electrical appliances.
"""

# Imports (Uncomment the line below if running in Google Colab)
# !pip install torch numpy

import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

# ==============================================================================
# Step 1.1: Generate Targeted Smart-Home Command Dataset & Custom Hindi Character Tokenizer
# We construct a high-quality dataset of Hindi voice/text commands for controlling
# appliances (lights, fans, ACs, etc.) and build a custom character-level tokenizer
# so the model works with individual letters and diacritics directly.
# ==============================================================================

appliances_map = {
    "पंखा": "FAN",
    "बत्ती": "LIGHT",
    "लाइट": "LIGHT",
    "एसी": "AC",
    "टीवी": "TV",
    "गीजर": "GEYSER",
    "कूलर": "COOLER",
    "बल्ब": "BULB"
}

on_phrases = ["चालू करो", "ऑन करो", "चला दो", "खोल दो", "चालू कर दो", "चलाओ"]
off_phrases = ["बंद करो", "ऑफ करो", "बुझा दो", "बंद कर दो"]

raw_corpus = []
for _ in range(8000):
    app_hi, app_en = random.choice(list(appliances_map.items()))
    state = random.choice(["ON", "OFF"])
    phrase = random.choice(on_phrases if state == "ON" else off_phrases)

    # Realistic human query and clean target token sequence
    input_query = f"{app_hi} {phrase}"
    target_action = f"{state}_{app_en}"

    # Format as: input_query -> target_action
    raw_corpus.append(f"{input_query} -> {target_action}")

# Build the Character Tokenizer
all_text = "\n".join(raw_corpus)
chars = sorted(list(set(all_text))) + ['<PAD>', '<UNK>']
vocab_size = len(chars)
char_to_id = {ch: i for i, ch in enumerate(chars)}
id_to_char = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [char_to_id.get(c, char_to_id['<UNK>']) for c in s]

def decode(l):
    return ''.join([id_to_char.get(i, '') for i in l])

print(f"Custom Vocabulary Size: {vocab_size} unique characters")
print(f"Sample encoded/decoded: {raw_corpus[0]} -> {encode(raw_corpus[0])}")

# Tokenize dataset and split into train/val binary arrays
smart_home_tokens = encode(all_text)
smart_home_token_ids = np.array(smart_home_tokens, dtype=np.uint16)

n_sh = int(len(smart_home_token_ids) * 0.9)
sh_train_ids = smart_home_token_ids[:n_sh]
sh_val_ids = smart_home_token_ids[n_sh:]

current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, "..", "data")
os.makedirs(data_dir, exist_ok=True)

sh_train_ids.tofile(os.path.join(data_dir, 'train.bin'))
sh_val_ids.tofile(os.path.join(data_dir, 'val.bin'))

print("Dataset prepared using custom character-level tokenizer.")
print(f"Saved {len(sh_train_ids)} train and {len(sh_val_ids)} validation tokens.")
for sample in raw_corpus[:5]:
    print(f"Sample: {sample}")


# ==============================================================================
# Step 1.2: Model Architecture & Data Loaders Setup
# ==============================================================================

batch_size = 16
block_size = 64
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 5

# Micro-model dimensions
n_embd = 64
n_head = 2
n_layer = 2
dropout = 0.1

print(f"\nUsing device: {device}")

def get_batch(split):
    fname = 'train.bin' if split == 'train' else 'val.bin'
    filename = os.path.join(data_dir, fname) if os.path.exists(os.path.join(data_dir, fname)) else fname
    data = np.memmap(filename, dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    """ One head of causal self-attention """
    def __init__(self, head_size):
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
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    """ Multiple heads of self-attention in parallel """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    """ A simple linear layer followed by a non-linearity """
    def __init__(self, n_embd):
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
    """ Transformer block: communication followed by computation """
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens, stop_token_id=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if stop_token_id is not None and idx_next.item() == stop_token_id:
                break
        return idx


# ==============================================================================
# Step 1.3: Train Character-Level Smart-Home Model
# ==============================================================================

model = GPTLanguageModel(vocab_size=vocab_size).to(device)
print(f"Model instantiated! Vocab Size: {vocab_size} | Param Count: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
max_iters = 1500
eval_interval = 150

print("Training model on raw Hindi commands...")
start_time = time.time()

for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss(model)
        print(f"Step {iter:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

end_time = time.time()
print(f"Training completed in {(end_time - start_time)/60:.2f} minutes.")

# ==============================================================================
# Save Checkpoint & Vocabulary
# ==============================================================================
checkpoint_data = {
    'model_state_dict': model.state_dict(),
    'vocab_size': vocab_size,
    'char_to_id': char_to_id,
    'id_to_char': id_to_char,
    'n_embd': n_embd,
    'n_head': n_head,
    'n_layer': n_layer,
    'block_size': block_size
}
current_dir = os.path.dirname(os.path.abspath(__file__))
checkpoint_dir = os.path.join(current_dir, "..", "checkpoints")
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(checkpoint_dir, 'hand_model.pt')
torch.save(checkpoint_data, checkpoint_path)
print(f"Model checkpoint saved to '{checkpoint_path}'!")


# ==============================================================================
# Step 1.4: Evaluate Direct Human Commands
# ==============================================================================

model.eval()
test_prompts = [
    "पंखा चालू करो ->",
    "बल्ब बंद करो ->",
    "एसी चला दो ->",
    "लाइट ऑफ करो ->"
]

newline_token_id = char_to_id.get('\n', None)

print("\n=== Testing Direct Human Commands ===\n")
for prompt in test_prompts:
    x = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    y = model.generate(x, max_new_tokens=15, stop_token_id=newline_token_id)
    decoded = decode(y[0].tolist())
    prediction = decoded.split('\n')[0]
    print(f"User Command: {prompt.replace(' ->', '')}")
    print(f"Model Predicted Action: {prediction}\n")
