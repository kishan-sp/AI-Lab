"""
Training script for Joint Intent & Device BIO Classifier (BiLSTM-CRF).
Trains on trilingual dataset, evaluates Intent & Slot metrics, and exports weights.
"""

import os
import json
import random
import time
import torch
from torch.utils.data import DataLoader
from dataset import Vocabulary, NLUDataset, collate_fn
from model import JointNLU_BiLSTM_CRF


def evaluate(model, dataloader, device):
    model.eval()
    total_samples = 0
    correct_intents = 0
    total_tokens = 0
    correct_tokens = 0
    perfect_slot_sequences = 0

    with torch.no_grad():
        for batch in dataloader:
            tokens = batch["tokens"].to(device)
            mask = batch["mask"].to(device)
            intents = batch["intents"].to(device)
            gold_tags = batch["tags"]

            outputs = model(tokens, mask)
            intent_preds = torch.argmax(outputs["intent_logits"], dim=-1)
            correct_intents += (intent_preds == intents).sum().item()

            # CRF Viterbi decoding
            decoded_tags = model.decode_slots(outputs["emissions"], mask)

            for b in range(len(decoded_tags)):
                seq_len = batch["lengths"][b]
                pred_seq = decoded_tags[b]
                true_seq = gold_tags[b, :seq_len].tolist()

                if pred_seq == true_seq:
                    perfect_slot_sequences += 1

                for p, t in zip(pred_seq, true_seq):
                    if p == t:
                        correct_tokens += 1
                total_tokens += seq_len

            total_samples += len(intents)

    intent_acc = correct_intents / total_samples if total_samples > 0 else 0.0
    slot_token_acc = correct_tokens / total_tokens if total_tokens > 0 else 0.0
    slot_seq_acc = perfect_slot_sequences / total_samples if total_samples > 0 else 0.0

    return {
        "intent_accuracy": intent_acc,
        "slot_token_accuracy": slot_token_acc,
        "slot_sequence_accuracy": slot_seq_acc
    }


def train():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, "..", "data", "dataset.json")
    export_dir = os.path.join(current_dir, "..", "export")
    os.makedirs(export_dir, exist_ok=True)

    print("=== Joint NLU (BiLSTM-CRF) Training ===")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run generate_dataset.py first.")

    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    print(f"Loaded {len(samples)} trilingual samples.")

    # 1. Build Vocabulary
    vocab = Vocabulary()
    vocab.build_vocab(samples)
    print(f"Vocabulary: {len(vocab.word2idx)} unique words | {len(vocab.intent2idx)} intents | {len(vocab.tag2idx)} BIO tags")

    # 2. Train/Val Split (85/15)
    random.seed(42)
    random.shuffle(samples)
    n_train = int(len(samples) * 0.85)
    train_samples = samples[:n_train]
    val_samples = samples[n_train:]

    train_dataset = NLUDataset(train_samples, vocab)
    val_dataset = NLUDataset(val_samples, vocab)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    # 3. Model Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    config = {
        "vocab_size": len(vocab.word2idx),
        "num_intents": len(vocab.intent2idx),
        "num_tags": len(vocab.tag2idx),
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 2,
        "dropout": 0.2,
        "pad_idx": Vocabulary.PAD_ID
    }

    model = JointNLU_BiLSTM_CRF(**config).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model instantiated! Total trainable parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 20

    best_score = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            tokens = batch["tokens"].to(device)
            mask = batch["mask"].to(device)
            intents = batch["intents"].to(device)
            tags = batch["tags"].to(device)

            optimizer.zero_grad()
            outputs = model(tokens, mask, intents=intents, tags=tags)
            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)

        # Evaluation
        metrics = evaluate(model, val_loader, device)
        overall_score = (metrics["intent_accuracy"] + metrics["slot_sequence_accuracy"]) / 2

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Loss: {avg_loss:.4f} | "
            f"Intent Acc: {metrics['intent_accuracy']*100:.2f}% | "
            f"Slot Token Acc: {metrics['slot_token_accuracy']*100:.2f}% | "
            f"Slot Exact Seq: {metrics['slot_sequence_accuracy']*100:.2f}%"
        )

        if overall_score > best_score:
            best_score = overall_score
            # Save weights, vocabulary, and config
            torch.save(model.state_dict(), os.path.join(export_dir, "model.pt"))
            with open(os.path.join(export_dir, "vocab.json"), "w", encoding="utf-8") as vf:
                json.dump(vocab.to_dict(), vf, ensure_ascii=False, indent=2)
            with open(os.path.join(export_dir, "config.json"), "w", encoding="utf-8") as cf:
                json.dump(config, cf, indent=2)

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f}s!")
    print(f"Best checkpoint saved to: {export_dir}")


if __name__ == "__main__":
    train()

