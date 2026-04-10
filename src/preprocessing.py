"""
Preprocessing Module
====================
Data loading, normalization, vocabulary building, splitting,
and PyTorch DataLoader creation for the code-mixed POS tagging pipeline.
"""

import os
import re
import random
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


# ─── Constants ────────────────────────────────────────────────────────────────
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_TAG = "<PAD>"
PAD_IDX = 0
UNK_IDX = 1

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_conll_data(filepath: str) -> List[List[Tuple[str, str, str]]]:
    """
    Load data from CoNLL-format file.
    
    Each line: token\\tlanguage_tag\\tpos_tag
    Sentences separated by blank lines.
    
    Returns:
        List of sentences, where each sentence is a list of
        (token, language_tag, pos_tag) tuples.
    """
    sentences = []
    current_sentence = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "":
                if current_sentence:
                    sentences.append(current_sentence)
                    current_sentence = []
            else:
                parts = line.split("\t")
                if len(parts) >= 3:
                    token, lang, pos = parts[0], parts[1], parts[2]
                    current_sentence.append((token, lang, pos))
                elif len(parts) == 2:
                    # Handle format without language tag
                    token, pos = parts[0], parts[1]
                    current_sentence.append((token, "unk", pos))

    # Don't forget the last sentence
    if current_sentence:
        sentences.append(current_sentence)

    return sentences


def load_all_splits(data_dir: str) -> Dict[str, List]:
    """Load train, val, and test splits from a directory."""
    splits = {}
    for split in ["train", "val", "test"]:
        filepath = os.path.join(data_dir, f"hi_en_{split}.conll")
        if os.path.exists(filepath):
            splits[split] = load_conll_data(filepath)
            print(f"Loaded {split}: {len(splits[split])} sentences")
        else:
            print(f"Warning: {filepath} not found")
    return splits


# ─── Text Normalization ──────────────────────────────────────────────────────

def normalize_token(token: str) -> str:
    """
    Normalize a single token:
    - Lowercase
    - Handle repeated characters (e.g., 'soooo' → 'soo')
    - Normalize common social media patterns
    """
    # Lowercase
    normalized = token.lower()

    # Reduce repeated characters (more than 2) to max 2
    normalized = re.sub(r'(.)\1{2,}', r'\1\1', normalized)

    # Normalize common patterns
    # URLs → <URL>
    if re.match(r'https?://\S+', normalized):
        return "<URL>"

    # Mentions → <MENTION>
    if normalized.startswith("@"):
        return "<MENTION>"

    # Hashtags → keep but mark
    if normalized.startswith("#"):
        return "<HASHTAG>"

    return normalized


def normalize_sentences(sentences: List[List[Tuple]]) -> List[List[Tuple]]:
    """Normalize all tokens in all sentences."""
    normalized = []
    for sent in sentences:
        norm_sent = []
        for token, lang, pos in sent:
            norm_token = normalize_token(token)
            norm_sent.append((norm_token, lang, pos))
        normalized.append(norm_sent)
    return normalized


# ─── Vocabulary Building ─────────────────────────────────────────────────────

class Vocabulary:
    """Token or tag vocabulary with index mappings."""

    def __init__(self, name: str = "vocab"):
        self.name = name
        self.token2idx = {}
        self.idx2token = {}
        self.token_counts = Counter()
        self.frozen = False

    def build(self, sentences: List[List[Tuple]], field: str = "token",
              min_freq: int = 1, add_specials: bool = True):
        """
        Build vocabulary from sentences.
        
        Args:
            sentences: List of sentences (list of tuples)
            field: 'token' or 'pos' to select which field to build vocab for
            min_freq: Minimum frequency threshold
            add_specials: Whether to add PAD and UNK tokens
        """
        field_idx = 0 if field == "token" else 2

        # Count frequencies
        for sent in sentences:
            for tup in sent:
                self.token_counts[tup[field_idx]] += 1

        # Build mappings
        if add_specials:
            self.token2idx[PAD_TOKEN] = PAD_IDX
            self.idx2token[PAD_IDX] = PAD_TOKEN
            self.token2idx[UNK_TOKEN] = UNK_IDX
            self.idx2token[UNK_IDX] = UNK_TOKEN
            next_idx = 2
        else:
            next_idx = 0

        for token, count in self.token_counts.most_common():
            if count >= min_freq and token not in self.token2idx:
                self.token2idx[token] = next_idx
                self.idx2token[next_idx] = token
                next_idx += 1

        self.frozen = True
        return self

    def encode(self, token: str) -> int:
        """Convert token to index."""
        return self.token2idx.get(token, self.token2idx.get(UNK_TOKEN, 0))

    def decode(self, idx: int) -> str:
        """Convert index to token."""
        return self.idx2token.get(idx, UNK_TOKEN)

    def __len__(self):
        return len(self.token2idx)

    def __contains__(self, token):
        return token in self.token2idx


def build_vocabularies(train_sentences: List[List[Tuple]],
                       min_freq: int = 1) -> Tuple['Vocabulary', 'Vocabulary']:
    """
    Build token and POS tag vocabularies from training data.
    
    Returns:
        (token_vocab, tag_vocab)
    """
    token_vocab = Vocabulary("tokens")
    token_vocab.build(train_sentences, field="token", min_freq=min_freq, add_specials=True)

    tag_vocab = Vocabulary("tags")
    tag_vocab.build(train_sentences, field="pos", min_freq=1, add_specials=True)

    print(f"Token vocabulary: {len(token_vocab)} entries")
    print(f"Tag vocabulary: {len(tag_vocab)} entries")
    print(f"Tags: {list(tag_vocab.token2idx.keys())}")

    return token_vocab, tag_vocab


# ─── PyTorch Dataset ──────────────────────────────────────────────────────────

class POSDataset(Dataset):
    """PyTorch Dataset for POS tagging."""

    def __init__(self, sentences: List[List[Tuple]],
                 token_vocab: Vocabulary, tag_vocab: Vocabulary):
        self.sentences = sentences
        self.token_vocab = token_vocab
        self.tag_vocab = tag_vocab

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sent = self.sentences[idx]
        tokens = [normalize_token(t[0]) for t in sent]
        tags = [t[2] for t in sent]

        token_ids = torch.tensor([self.token_vocab.encode(t) for t in tokens],
                                 dtype=torch.long)
        tag_ids = torch.tensor([self.tag_vocab.encode(t) for t in tags],
                               dtype=torch.long)

        return token_ids, tag_ids, len(sent)


def collate_fn(batch):
    """
    Custom collate function for padding sequences.
    
    Returns:
        token_ids: (batch_size, max_len)
        tag_ids: (batch_size, max_len)
        lengths: (batch_size,)
        mask: (batch_size, max_len) - attention mask
    """
    token_ids, tag_ids, lengths = zip(*batch)

    # Pad sequences
    token_ids_padded = pad_sequence(token_ids, batch_first=True, padding_value=PAD_IDX)
    tag_ids_padded = pad_sequence(tag_ids, batch_first=True, padding_value=PAD_IDX)

    # Create attention mask (1 for real tokens, 0 for padding)
    lengths_tensor = torch.tensor(lengths, dtype=torch.long)
    max_len = token_ids_padded.size(1)
    mask = torch.arange(max_len).unsqueeze(0) < lengths_tensor.unsqueeze(1)

    return token_ids_padded, tag_ids_padded, lengths_tensor, mask


def create_dataloaders(train_sents, val_sents, test_sents,
                       token_vocab, tag_vocab,
                       batch_size: int = 32) -> Dict[str, DataLoader]:
    """Create DataLoaders for all splits."""
    train_dataset = POSDataset(train_sents, token_vocab, tag_vocab)
    val_dataset = POSDataset(val_sents, token_vocab, tag_vocab)
    test_dataset = POSDataset(test_sents, token_vocab, tag_vocab)

    loaders = {
        "train": DataLoader(train_dataset, batch_size=batch_size,
                            shuffle=True, collate_fn=collate_fn),
        "val": DataLoader(val_dataset, batch_size=batch_size,
                          shuffle=False, collate_fn=collate_fn),
        "test": DataLoader(test_dataset, batch_size=batch_size,
                           shuffle=False, collate_fn=collate_fn),
    }

    for name, loader in loaders.items():
        print(f"  {name}: {len(loader.dataset)} samples, {len(loader)} batches")

    return loaders


# ─── Utility Functions ────────────────────────────────────────────────────────

def get_sentences_as_token_tag_pairs(sentences: List[List[Tuple]]) -> List[List[Tuple[str, str]]]:
    """Convert sentences to simple (token, tag) pairs."""
    return [[(t[0], t[2]) for t in sent] for sent in sentences]


def get_tokens_and_tags(sentences: List[List[Tuple]]):
    """Extract separate token and tag lists from sentences."""
    all_tokens = []
    all_tags = []
    for sent in sentences:
        tokens = [t[0] for t in sent]
        tags = [t[2] for t in sent]
        all_tokens.append(tokens)
        all_tags.append(tags)
    return all_tokens, all_tags


def compute_dataset_stats(sentences: List[List[Tuple]]) -> Dict:
    """Compute statistics for a dataset split."""
    n_sents = len(sentences)
    lengths = [len(s) for s in sentences]
    tag_counts = Counter()
    lang_counts = Counter()
    token_counts = Counter()

    for sent in sentences:
        for token, lang, pos in sent:
            tag_counts[pos] += 1
            lang_counts[lang] += 1
            token_counts[normalize_token(token)] += 1

    return {
        "num_sentences": n_sents,
        "num_tokens": sum(lengths),
        "avg_length": np.mean(lengths),
        "std_length": np.std(lengths),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "vocab_size": len(token_counts),
        "tag_distribution": dict(tag_counts.most_common()),
        "language_distribution": dict(lang_counts.most_common()),
    }


if __name__ == "__main__":
    # Quick test
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    splits = load_all_splits(data_dir)
    
    if "train" in splits:
        print("\nSample sentence:")
        for token, lang, pos in splits["train"][0]:
            print(f"  {token:20s} {lang:5s} {pos}")
        
        print("\nBuilding vocabularies...")
        token_vocab, tag_vocab = build_vocabularies(splits["train"])
        
        print("\nDataset stats:")
        for name, sents in splits.items():
            stats = compute_dataset_stats(sents)
            print(f"  {name}: {stats['num_sentences']} sents, "
                  f"{stats['num_tokens']} tokens, "
                  f"avg_len={stats['avg_length']:.1f}")
