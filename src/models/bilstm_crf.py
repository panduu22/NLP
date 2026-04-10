"""
BiLSTM-CRF Model for POS Tagging
==================================
Bidirectional LSTM with a Conditional Random Field layer
for structured sequence prediction. The CRF layer models
transition constraints between tags.

Implementation follows the PyTorch tutorial approach with
custom Viterbi decoding and forward algorithm.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple


def log_sum_exp(vec: torch.Tensor) -> torch.Tensor:
    """
    Compute log(sum(exp(x))) in a numerically stable way.
    
    Args:
        vec: (batch_size, tagset_size) or (tagset_size,)
    
    Returns:
        Scalar or (batch_size,) log-sum-exp values
    """
    max_score = vec.max(dim=-1, keepdim=True)[0]
    return max_score.squeeze(-1) + \
        torch.log(torch.sum(torch.exp(vec - max_score), dim=-1))


class CRFLayer(nn.Module):
    """
    Linear-chain CRF layer.
    
    Models tag-tag transition probabilities to enforce
    valid tag sequences. Uses:
    - Forward algorithm for computing partition function (training)
    - Viterbi algorithm for finding best tag sequence (inference)
    """

    def __init__(self, tagset_size: int, pad_idx: int = 0):
        super(CRFLayer, self).__init__()

        self.tagset_size = tagset_size
        self.pad_idx = pad_idx

        # Transition matrix: transitions[i][j] = score of transitioning
        # from tag j to tag i
        self.transitions = nn.Parameter(
            torch.randn(tagset_size, tagset_size)
        )

        # Enforce no transitions to the start or from the end
        # Use special START and STOP tag indices
        self.start_idx = tagset_size  # Virtual start tag
        self.stop_idx = tagset_size + 1  # Virtual stop tag

        # Extended transitions including START and STOP
        self.start_transitions = nn.Parameter(torch.randn(tagset_size))
        self.stop_transitions = nn.Parameter(torch.randn(tagset_size))

        # Penalize transitions to/from PAD
        self._init_constraints()

    def _init_constraints(self):
        """Initialize transition constraints."""
        with torch.no_grad():
            # Discourage transitions to PAD (except from PAD)
            self.transitions[self.pad_idx, :] = -10000.0
            self.transitions[:, self.pad_idx] = -10000.0
            self.transitions[self.pad_idx, self.pad_idx] = 0.0

            # Discourage starting with PAD
            self.start_transitions[self.pad_idx] = -10000.0

    def forward_algorithm(self, emissions: torch.Tensor,
                          mask: torch.Tensor) -> torch.Tensor:
        """
        Compute the partition function (log Z) using the forward algorithm.
        
        Args:
            emissions: (batch_size, seq_len, tagset_size) emission scores
            mask: (batch_size, seq_len) boolean mask
            
        Returns:
            (batch_size,) log partition function values
        """
        batch_size, seq_len, tagset_size = emissions.shape

        # Initialize with start transitions + first emission
        # alpha: (B, T)
        alpha = self.start_transitions + emissions[:, 0]

        for t in range(1, seq_len):
            # alpha_t: (B, T, 1) + (T, T) + (B, 1, T) → (B, T, T)
            # For each current tag i, sum over all previous tags j
            emit_scores = emissions[:, t].unsqueeze(1)  # (B, 1, T)
            trans_scores = self.transitions.unsqueeze(0)  # (1, T, T)
            alpha_expand = alpha.unsqueeze(2)  # (B, T, 1)

            scores = alpha_expand + trans_scores + emit_scores  # (B, T, T)
            new_alpha = log_sum_exp(scores)  # (B, T)

            # Apply mask: keep old alpha for padded positions
            mask_t = mask[:, t].unsqueeze(1)  # (B, 1)
            alpha = torch.where(mask_t, new_alpha, alpha)

        # Add stop transitions
        alpha = alpha + self.stop_transitions
        return log_sum_exp(alpha)  # (B,)

    def score_sequence(self, emissions: torch.Tensor,
                       tags: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
        """
        Compute the score of a given tag sequence.
        
        Args:
            emissions: (batch_size, seq_len, tagset_size) emission scores
            tags: (batch_size, seq_len) tag indices
            mask: (batch_size, seq_len) boolean mask
            
        Returns:
            (batch_size,) sequence scores
        """
        batch_size, seq_len, _ = emissions.shape

        # Start transition + first emission
        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for t in range(1, seq_len):
            # Transition score from tags[t-1] to tags[t]
            trans = self.transitions[tags[:, t], tags[:, t - 1]]
            # Emission score for tags[t]
            emit = emissions[:, t].gather(1, tags[:, t].unsqueeze(1)).squeeze(1)

            # Mask: only add scores for non-padded positions
            mask_t = mask[:, t].float()
            score += (trans + emit) * mask_t

        # Stop transition from last real tag
        # Find the last tag for each sequence
        lengths = mask.long().sum(dim=1) - 1  # (B,)
        last_tags = tags.gather(1, lengths.unsqueeze(1)).squeeze(1)  # (B,)
        score += self.stop_transitions[last_tags]

        return score

    def viterbi_decode(self, emissions: torch.Tensor,
                       mask: torch.Tensor) -> List[List[int]]:
        """
        Find the best tag sequence using Viterbi decoding.
        
        Args:
            emissions: (batch_size, seq_len, tagset_size)
            mask: (batch_size, seq_len) boolean mask
            
        Returns:
            List of lists of tag indices (best paths)
        """
        batch_size, seq_len, tagset_size = emissions.shape

        # Initialize
        viterbi = self.start_transitions + emissions[:, 0]  # (B, T)
        backpointers = []

        for t in range(1, seq_len):
            # viterbi_expand: (B, T, 1) + (T, T) → (B, T, T)
            viterbi_expand = viterbi.unsqueeze(2) + self.transitions.unsqueeze(0)

            # Best previous tag for each current tag
            best_scores, best_tags = viterbi_expand.max(dim=1)  # (B, T)
            backpointers.append(best_tags)

            # Add emission scores
            new_viterbi = best_scores + emissions[:, t]

            # Apply mask
            mask_t = mask[:, t].unsqueeze(1)
            viterbi = torch.where(mask_t, new_viterbi, viterbi)

        # Add stop transitions
        viterbi += self.stop_transitions

        # Backtrack
        best_paths = []
        best_last_tags = viterbi.argmax(dim=-1)  # (B,)
        lengths = mask.long().sum(dim=1)  # (B,)

        for b in range(batch_size):
            seq_length = lengths[b].item()
            path = [best_last_tags[b].item()]

            for t in range(len(backpointers) - 1, -1, -1):
                if t < seq_length - 1:
                    path.append(backpointers[t][b, path[-1]].item())

            path.reverse()
            best_paths.append(path[:seq_length])

        return best_paths

    def neg_log_likelihood(self, emissions: torch.Tensor,
                           tags: torch.Tensor,
                           mask: torch.Tensor) -> torch.Tensor:
        """
        Compute CRF negative log-likelihood loss.
        
        loss = log Z(x) - score(x, y)
        
        Args:
            emissions: (batch_size, seq_len, tagset_size)
            tags: (batch_size, seq_len)
            mask: (batch_size, seq_len)
            
        Returns:
            Scalar loss (mean over batch)
        """
        # Partition function
        log_Z = self.forward_algorithm(emissions, mask)  # (B,)
        # Score of gold sequence
        gold_score = self.score_sequence(emissions, tags, mask)  # (B,)
        # NLL loss
        loss = (log_Z - gold_score).mean()
        return loss


class BiLSTMCRF(nn.Module):
    """
    BiLSTM-CRF model for sequence labeling.
    
    Architecture:
        Embedding → Dropout → BiLSTM → Dropout → Linear → CRF
    
    The CRF layer replaces the simple argmax decoder,
    modeling tag-tag transitions for structured prediction.
    """

    def __init__(self, vocab_size: int, tagset_size: int,
                 embedding_dim: int = 128, hidden_dim: int = 256,
                 num_layers: int = 2, dropout: float = 0.5,
                 pad_idx: int = 0):
        """
        Initialize BiLSTM-CRF model.
        
        Args:
            vocab_size: Token vocabulary size
            tagset_size: Number of POS tags
            embedding_dim: Embedding dimension
            hidden_dim: LSTM hidden dimension (per direction)
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            pad_idx: Padding index
        """
        super(BiLSTMCRF, self).__init__()

        self.hidden_dim = hidden_dim
        self.tagset_size = tagset_size
        self.pad_idx = pad_idx

        # Embedding
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_idx
        )
        self.embed_dropout = nn.Dropout(dropout)

        # BiLSTM encoder
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.lstm_dropout = nn.Dropout(dropout)

        # Emission projection
        self.fc = nn.Linear(hidden_dim * 2, tagset_size)

        # CRF decoder
        self.crf = CRFLayer(tagset_size, pad_idx=pad_idx)

    def _get_emissions(self, token_ids: torch.Tensor,
                       lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute emission scores from BiLSTM.
        
        Returns:
            emissions: (batch_size, seq_len, tagset_size)
        """
        embeds = self.embedding(token_ids)
        embeds = self.embed_dropout(embeds)

        if lengths is not None:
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

        lstm_out = self.lstm_dropout(lstm_out)
        emissions = self.fc(lstm_out)
        return emissions

    def forward(self, token_ids: torch.Tensor,
                tags: torch.Tensor,
                lengths: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass — compute CRF loss.
        
        Args:
            token_ids: (B, L) token indices
            tags: (B, L) gold tag indices
            lengths: (B,) sequence lengths
            mask: (B, L) boolean mask
            
        Returns:
            Scalar NLL loss
        """
        emissions = self._get_emissions(token_ids, lengths)
        loss = self.crf.neg_log_likelihood(emissions, tags, mask)
        return loss

    def predict(self, token_ids: torch.Tensor,
                lengths: torch.Tensor,
                mask: torch.Tensor) -> List[List[int]]:
        """
        Predict best tag sequences using Viterbi decoding.
        
        Returns:
            List of lists of tag indices
        """
        self.eval()
        with torch.no_grad():
            emissions = self._get_emissions(token_ids, lengths)
            best_paths = self.crf.viterbi_decode(emissions, mask)
        return best_paths

    def compute_loss(self, token_ids, tags, lengths, mask):
        """Alias for forward() for consistent API."""
        return self.forward(token_ids, tags, lengths, mask)

    def get_params(self) -> Dict:
        """Return model parameters for documentation."""
        return {
            "model": "BiLSTM-CRF",
            "embedding_dim": self.embedding.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "tagset_size": self.tagset_size,
            "total_params": sum(p.numel() for p in self.parameters()),
            "trainable_params": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
