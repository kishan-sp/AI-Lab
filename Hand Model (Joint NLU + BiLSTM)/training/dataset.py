"""
Dataset and Vocabulary utilities for Joint Intent & Device BIO Classifier.
"""

import json
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Any, Tuple


class Vocabulary:
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self):
        self.word2idx = {self.PAD_TOKEN: self.PAD_ID, self.UNK_TOKEN: self.UNK_ID}
        self.idx2word = {self.PAD_ID: self.PAD_TOKEN, self.UNK_ID: self.UNK_TOKEN}

        self.intent2idx: Dict[str, int] = {}
        self.idx2intent: Dict[int, str] = {}

        self.tag2idx: Dict[str, int] = {"<PAD>": 0}
        self.idx2tag: Dict[int, str] = {0: "<PAD>"}

    def build_vocab(self, samples: List[Dict[str, Any]]):
        for sample in samples:
            # Word vocab
            for token in sample["tokens"]:
                word = token.lower()
                if word not in self.word2idx:
                    idx = len(self.word2idx)
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word

            # Intent vocab
            intent = sample["intent"]
            if intent not in self.intent2idx:
                idx = len(self.intent2idx)
                self.intent2idx[intent] = idx
                self.idx2intent[idx] = intent

            # Tag vocab
            for tag in sample["slots"]:
                if tag not in self.tag2idx:
                    idx = len(self.tag2idx)
                    self.tag2idx[tag] = idx
                    self.idx2tag[idx] = tag

    def encode_tokens(self, tokens: List[str]) -> List[int]:
        return [self.word2idx.get(t.lower(), self.UNK_ID) for t in tokens]

    def encode_intent(self, intent: str) -> int:
        return self.intent2idx[intent]

    def encode_tags(self, tags: List[str]) -> List[int]:
        return [self.tag2idx[t] for t in tags]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "word2idx": self.word2idx,
            "intent2idx": self.intent2idx,
            "tag2idx": self.tag2idx,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Vocabulary":
        vocab = cls()
        vocab.word2idx = data["word2idx"]
        vocab.idx2word = {int(v): k for k, v in data["word2idx"].items()}

        vocab.intent2idx = data["intent2idx"]
        vocab.idx2intent = {int(v): k for k, v in data["intent2idx"].items()}

        vocab.tag2idx = data["tag2idx"]
        vocab.idx2tag = {int(v): k for k, v in data["tag2idx"].items()}
        return vocab


class NLUDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]], vocab: Vocabulary):
        self.samples = samples
        self.vocab = vocab

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        token_ids = self.vocab.encode_tokens(s["tokens"])
        intent_id = self.vocab.encode_intent(s["intent"])
        tag_ids = self.vocab.encode_tags(s["slots"])

        return {
            "token_ids": token_ids,
            "intent_id": intent_id,
            "tag_ids": tag_ids,
            "raw_text": s["text"],
            "tokens": s["tokens"]
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    lengths = [len(item["token_ids"]) for item in batch]
    max_len = max(lengths)

    batch_size = len(batch)
    padded_tokens = torch.zeros((batch_size, max_len), dtype=torch.long)
    padded_tags = torch.zeros((batch_size, max_len), dtype=torch.long)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    intents = torch.zeros(batch_size, dtype=torch.long)

    for i, item in enumerate(batch):
        l = len(item["token_ids"])
        padded_tokens[i, :l] = torch.tensor(item["token_ids"], dtype=torch.long)
        padded_tags[i, :l] = torch.tensor(item["tag_ids"], dtype=torch.long)
        mask[i, :l] = True
        intents[i] = item["intent_id"]

    return {
        "tokens": padded_tokens,
        "tags": padded_tags,
        "mask": mask,
        "intents": intents,
        "lengths": lengths,
        "raw_texts": [item["raw_text"] for item in batch],
        "raw_tokens": [item["tokens"] for item in batch]
    }

