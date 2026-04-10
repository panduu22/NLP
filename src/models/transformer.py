"""
Transformer-Based Model for POS Tagging
=========================================
Fine-tunes XLM-RoBERTa (xlm-roberta-base) for token-level
POS tagging on code-mixed text.

Handles subword tokenization alignment to map predictions
back to original tokens.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    AutoConfig,
    get_linear_schedule_with_warmup,
)
from typing import Dict, List, Optional, Tuple
import numpy as np


class TransformerPOSDataset(Dataset):
    """
    Dataset for transformer-based POS tagging.
    Handles subword tokenization and alignment.
    """

    def __init__(self, sentences: List[List[Tuple]],
                 tokenizer, tag2idx: Dict[str, int],
                 max_length: int = 128):
        """
        Args:
            sentences: List of sentences [(token, lang, pos), ...]
            tokenizer: Hugging Face tokenizer
            tag2idx: Tag to index mapping
            max_length: Maximum sequence length
        """
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.tag2idx = tag2idx
        self.max_length = max_length
        self.pad_tag_id = tag2idx.get("<PAD>", -100)

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sent = self.sentences[idx]
        tokens = [t[0] for t in sent]
        tags = [t[2] for t in sent]

        # Tokenize with subword alignment
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Align labels with subword tokens
        word_ids = encoding.word_ids()
        aligned_labels = []
        previous_word_idx = None

        for word_idx in word_ids:
            if word_idx is None:
                # Special tokens ([CLS], [SEP], [PAD])
                aligned_labels.append(-100)
            elif word_idx != previous_word_idx:
                # First subword of a word → use the real label
                if word_idx < len(tags):
                    aligned_labels.append(self.tag2idx.get(tags[word_idx], 0))
                else:
                    aligned_labels.append(-100)
            else:
                # Subsequent subwords → use -100 (ignore in loss)
                aligned_labels.append(-100)
            previous_word_idx = word_idx

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
            "word_ids": torch.tensor([w if w is not None else -1 for w in word_ids], dtype=torch.long),
        }


class TransformerTagger:
    """
    Transformer-based POS tagger using XLM-RoBERTa.
    
    Features:
    - Fine-tuning with AdamW and linear warmup
    - Subword-to-word alignment for predictions
    - Gradient accumulation for memory efficiency
    - Early stopping support
    """

    def __init__(self, model_name: str = "xlm-roberta-base",
                 tag2idx: Dict[str, int] = None,
                 idx2tag: Dict[int, str] = None,
                 max_length: int = 128,
                 device: str = None):
        """
        Initialize transformer tagger.
        
        Args:
            model_name: Pretrained model name
            tag2idx: Tag to index mapping
            idx2tag: Index to tag mapping
            max_length: Maximum sequence length
            device: 'cuda', 'mps', or 'cpu'
        """
        self.model_name = model_name
        self.tag2idx = tag2idx or {}
        self.idx2tag = idx2tag or {}
        self.max_length = max_length

        # Device selection
        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        print(f"Using device: {self.device}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Load model
        num_labels = len(tag2idx) if tag2idx else 14  # default
        config = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label={str(i): t for t, i in tag2idx.items()} if tag2idx else {},
            label2id=tag2idx if tag2idx else {},
        )
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_name, config=config, ignore_mismatched_sizes=True
        )
        self.model.to(self.device)

        self.is_fitted = False

    def create_dataset(self, sentences: List[List[Tuple]]) -> TransformerPOSDataset:
        """Create a dataset from sentences."""
        return TransformerPOSDataset(
            sentences, self.tokenizer, self.tag2idx, self.max_length
        )

    def train_model(self, train_sentences: List[List[Tuple]],
                    val_sentences: List[List[Tuple]],
                    epochs: int = 5,
                    batch_size: int = 16,
                    learning_rate: float = 2e-5,
                    warmup_ratio: float = 0.1,
                    weight_decay: float = 0.01,
                    grad_accum_steps: int = 1,
                    patience: int = 3,
                    save_path: str = None) -> Dict:
        """
        Train the transformer model.
        
        Args:
            train_sentences: Training data
            val_sentences: Validation data
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Peak learning rate
            warmup_ratio: Warmup ratio of total steps
            weight_decay: Weight decay for regularization
            grad_accum_steps: Gradient accumulation steps
            patience: Early stopping patience
            save_path: Path to save best model
            
        Returns:
            Training history dict
        """
        # Create datasets and loaders
        train_dataset = self.create_dataset(train_sentences)
        val_dataset = self.create_dataset(val_sentences)

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False
        )

        # Optimizer
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters()
                           if not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters()
                           if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=learning_rate
        )

        # Scheduler
        total_steps = len(train_loader) * epochs // grad_accum_steps
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, warmup_steps, total_steps
        )

        # Training loop
        history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(epochs):
            # ── Training ──
            self.model.train()
            epoch_loss = 0
            n_batches = 0

            for step, batch in enumerate(train_loader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

                loss = outputs.loss / grad_accum_steps
                loss.backward()
                epoch_loss += outputs.loss.item()
                n_batches += 1

                if (step + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            avg_train_loss = epoch_loss / n_batches

            # ── Validation ──
            val_loss, val_acc = self._evaluate_epoch(val_loader)

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_acc)

            print(f"Epoch {epoch + 1}/{epochs} | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Acc: {val_acc:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                if save_path:
                    self.save_model(save_path)
                    print(f"  → Model saved (val_loss={val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

        self.is_fitted = True
        return history

    def _evaluate_epoch(self, data_loader: DataLoader) -> Tuple[float, float]:
        """Evaluate model on a data loader."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        n_batches = 0

        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

                total_loss += outputs.loss.item()
                n_batches += 1

                # Compute accuracy (ignoring special tokens)
                preds = outputs.logits.argmax(dim=-1)
                mask = labels != -100
                correct += (preds[mask] == labels[mask]).sum().item()
                total += mask.sum().item()

        avg_loss = total_loss / max(n_batches, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

    def predict(self, sentences: List[List[Tuple]]) -> List[List[str]]:
        """
        Predict POS tags for sentences.
        
        Handles subword-to-word alignment to return one tag per original token.
        
        Args:
            sentences: List of sentences [(token, lang, pos), ...]
            
        Returns:
            List of lists of predicted tag strings
        """
        self.model.eval()
        all_predictions = []

        for sent in sentences:
            tokens = [t[0] for t in sent]

            encoding = self.tokenizer(
                tokens,
                is_split_into_words=True,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

            logits = outputs.logits.squeeze(0)  # (L, T)
            preds = logits.argmax(dim=-1).cpu().numpy()

            # Align subword predictions to original tokens
            word_ids = encoding.word_ids()
            word_preds = {}
            for idx, word_id in enumerate(word_ids):
                if word_id is not None and word_id not in word_preds:
                    pred_idx = preds[idx]
                    word_preds[word_id] = self.idx2tag.get(pred_idx, "X")

            # Build prediction list aligned with original tokens
            pred_tags = []
            for i in range(len(tokens)):
                pred_tags.append(word_preds.get(i, "X"))

            all_predictions.append(pred_tags)

        return all_predictions

    def save_model(self, path: str):
        """Save model and tokenizer."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def load_model(self, path: str):
        """Load model and tokenizer from path."""
        self.model = AutoModelForTokenClassification.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model.to(self.device)
        self.is_fitted = True

    def get_params(self) -> Dict:
        """Return model parameters for documentation."""
        return {
            "model": f"Transformer ({self.model_name})",
            "max_length": self.max_length,
            "device": str(self.device),
            "total_params": sum(p.numel() for p in self.model.parameters()),
            "trainable_params": sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            ),
        }
