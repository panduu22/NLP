"""
BiLSTM Model for POS Tagging
==============================
Bidirectional LSTM model with embedding layer and
linear projection for sequence labeling.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple


class BiLSTMTagger(nn.Module):
    """
    Bidirectional LSTM POS Tagger.
    
    Architecture:
        Embedding → Dropout → BiLSTM → Dropout → Linear → Softmax
    
    Supports:
    - Random or pretrained embeddings
    - Multi-layer BiLSTM with configurable hidden size
    - Dropout for regularization
    - Masked loss computation (ignores padding)
    """

    def __init__(self, vocab_size: int, tagset_size: int,
                 embedding_dim: int = 128, hidden_dim: int = 256,
                 num_layers: int = 2, dropout: float = 0.5,
                 pad_idx: int = 0,
                 pretrained_embeddings: Optional[torch.Tensor] = None):
        """
        Initialize BiLSTM tagger.
        
        Args:
            vocab_size: Size of token vocabulary
            tagset_size: Number of POS tags
            embedding_dim: Dimension of token embeddings
            hidden_dim: Hidden dimension of LSTM (per direction)
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            pad_idx: Padding index in vocabulary
            pretrained_embeddings: Optional pretrained embedding matrix
        """
        super(BiLSTMTagger, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tagset_size = tagset_size
        self.pad_idx = pad_idx

        # Embedding layer
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings, padding_idx=pad_idx, freeze=False
            )
            embedding_dim = pretrained_embeddings.size(1)
        else:
            self.embedding = nn.Embedding(
                vocab_size, embedding_dim, padding_idx=pad_idx
            )

        self.embed_dropout = nn.Dropout(dropout)

        # BiLSTM
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.lstm_dropout = nn.Dropout(dropout)

        # Output projection: BiLSTM outputs 2*hidden_dim
        self.fc = nn.Linear(hidden_dim * 2, tagset_size)

        # Loss function with padding mask
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=pad_idx)

    def forward(self, token_ids: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            token_ids: (batch_size, seq_len) token indices
            lengths: (batch_size,) actual sequence lengths
            
        Returns:
            logits: (batch_size, seq_len, tagset_size)
        """
        # Embedding
        embeds = self.embedding(token_ids)  # (B, L, E)
        embeds = self.embed_dropout(embeds)

        # Pack padded sequences for efficiency
        if lengths is not None:
            # Clamp lengths to be at least 1
            lengths_clamped = lengths.clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                embeds, lengths_clamped, batch_first=True, enforce_sorted=False
            )
            lstm_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                lstm_out, batch_first=True
            )
        else:
            lstm_out, _ = self.lstm(embeds)

        lstm_out = self.lstm_dropout(lstm_out)  # (B, L, 2H)

        # Project to tag space
        logits = self.fc(lstm_out)  # (B, L, T)

        return logits

    def compute_loss(self, logits: torch.Tensor,
                     tags: torch.Tensor) -> torch.Tensor:
        """
        Compute masked cross-entropy loss.
        
        Args:
            logits: (batch_size, seq_len, tagset_size)
            tags: (batch_size, seq_len)
            
        Returns:
            Scalar loss tensor
        """
        # Reshape for cross entropy: (B*L, T) vs (B*L,)
        logits_flat = logits.view(-1, self.tagset_size)
        tags_flat = tags.view(-1)
        return self.loss_fn(logits_flat, tags_flat)

    def predict(self, token_ids: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Predict POS tags (argmax of logits).
        
        Returns:
            predictions: (batch_size, seq_len) predicted tag indices
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(token_ids, lengths)
            predictions = logits.argmax(dim=-1)
        return predictions

    def get_params(self) -> Dict:
        """Return model parameters for documentation."""
        return {
            "model": "BiLSTM",
            "embedding_dim": self.embedding.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "tagset_size": self.tagset_size,
            "total_params": sum(p.numel() for p in self.parameters()),
            "trainable_params": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
