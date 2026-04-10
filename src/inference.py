"""
Inference Pipeline
===================
End-to-end POS tagging inference for raw code-mixed text.
Loads a trained model and performs tokenization + prediction.

Usage:
    python src/inference.py --model bilstm --sentence "yeh bohot accha hai bro"
    python src/inference.py --model crf --sentence "I think yeh important hai"
    python src/inference.py --model transformer --sentence "kya plans hain weekend ke liye"
"""

import os
import sys
import json
import argparse
import pickle
from typing import List, Tuple, Dict, Optional

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


class POSInferencePipeline:
    """
    End-to-end POS tagging inference pipeline.
    
    Supports all model types: baseline, crf, bilstm, bilstm_crf, transformer.
    Takes raw text → tokenizes → predicts POS tags.
    """

    def __init__(self, model_type: str, model_path: str = None,
                 data_dir: str = None, results_dir: str = None):
        """
        Initialize inference pipeline.
        
        Args:
            model_type: One of 'baseline', 'crf', 'bilstm', 'bilstm_crf', 'transformer'
            model_path: Path to saved model checkpoint
            data_dir: Path to data directory (for vocab loading)
            results_dir: Path to results directory
        """
        self.model_type = model_type
        self.model = None
        self.token_vocab = None
        self.tag_vocab = None
        self.device = None

        if data_dir is None:
            data_dir = os.path.join(PROJECT_ROOT, "data")
        if results_dir is None:
            results_dir = os.path.join(PROJECT_ROOT, "results")

        self.data_dir = data_dir
        self.results_dir = results_dir
        self.model_path = model_path

    def tokenize(self, sentence: str) -> List[str]:
        """
        Simple whitespace tokenizer for code-mixed text.
        Handles punctuation attached to words.
        """
        import re
        # Split on whitespace
        tokens = sentence.strip().split()
        
        # Further split punctuation from words
        expanded = []
        for token in tokens:
            # Separate trailing punctuation
            match = re.match(r'^(.*?)([.!?,;:]+)$', token)
            if match and match.group(1):
                expanded.append(match.group(1))
                expanded.append(match.group(2))
            else:
                expanded.append(token)
        
        return expanded

    def _create_pseudo_sentence(self, tokens: List[str]) -> List[Tuple]:
        """Create pseudo sentence tuples for model input."""
        return [(t, "unk", "X") for t in tokens]

    def load_baseline(self):
        """Load and train baseline model from data."""
        from src.preprocessing import load_all_splits
        from src.models.baseline import MajorityBaseline

        splits = load_all_splits(self.data_dir)
        self.model = MajorityBaseline()
        self.model.fit(splits["train"])

    def load_crf(self):
        """Load CRF model (retrain from data)."""
        from src.preprocessing import load_all_splits
        from src.features import extract_features_for_dataset
        from src.models.crf_model import CRFTagger

        splits = load_all_splits(self.data_dir)
        X_train, y_train = extract_features_for_dataset(splits["train"])

        self.model = CRFTagger(c1=0.1, c2=0.1, max_iterations=100)
        self.model.fit(X_train, y_train, verbose=False)

    def load_bilstm(self, checkpoint_path: str = None):
        """Load BiLSTM model from checkpoint."""
        from src.preprocessing import load_all_splits, normalize_sentences, build_vocabularies
        from src.models.bilstm import BiLSTMTagger
        from src.preprocessing import PAD_IDX

        # Load vocab
        splits = load_all_splits(self.data_dir)
        train_norm = normalize_sentences(splits["train"])
        self.token_vocab, self.tag_vocab = build_vocabularies(train_norm)

        if checkpoint_path is None:
            checkpoint_path = os.path.join(self.results_dir, "bilstm_best.pt")

        self.device = torch.device("cpu")
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")

        self.model = BiLSTMTagger(
            vocab_size=len(self.token_vocab),
            tagset_size=len(self.tag_vocab),
            embedding_dim=128,
            hidden_dim=256,
            num_layers=2,
            dropout=0.0,  # No dropout at inference
            pad_idx=PAD_IDX,
        )

        if os.path.exists(checkpoint_path):
            state = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state)
            print(f"Loaded BiLSTM checkpoint: {checkpoint_path}")
        else:
            print(f"Warning: No checkpoint found at {checkpoint_path}")

        self.model.to(self.device)
        self.model.eval()

    def load_bilstm_crf(self, checkpoint_path: str = None):
        """Load BiLSTM-CRF model from checkpoint."""
        from src.preprocessing import load_all_splits, normalize_sentences, build_vocabularies
        from src.models.bilstm_crf import BiLSTMCRF
        from src.preprocessing import PAD_IDX

        splits = load_all_splits(self.data_dir)
        train_norm = normalize_sentences(splits["train"])
        self.token_vocab, self.tag_vocab = build_vocabularies(train_norm)

        if checkpoint_path is None:
            checkpoint_path = os.path.join(self.results_dir, "bilstm_crf_best.pt")

        self.device = torch.device("cpu")
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")

        self.model = BiLSTMCRF(
            vocab_size=len(self.token_vocab),
            tagset_size=len(self.tag_vocab),
            embedding_dim=128,
            hidden_dim=256,
            num_layers=2,
            dropout=0.0,
            pad_idx=PAD_IDX,
        )

        if os.path.exists(checkpoint_path):
            state = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state)
            print(f"Loaded BiLSTM-CRF checkpoint: {checkpoint_path}")
        else:
            print(f"Warning: No checkpoint found at {checkpoint_path}")

        self.model.to(self.device)
        self.model.eval()

    def load_transformer(self, model_path: str = None):
        """Load transformer model."""
        from src.preprocessing import load_all_splits, build_vocabularies
        from src.models.transformer import TransformerTagger

        splits = load_all_splits(self.data_dir)
        _, self.tag_vocab = build_vocabularies(splits["train"])

        tag2idx = {}
        idx2tag = {}
        for tag, idx in self.tag_vocab.token2idx.items():
            if tag != "<PAD>":
                new_idx = len(tag2idx)
                tag2idx[tag] = new_idx
                idx2tag[new_idx] = tag
        if "<PAD>" not in tag2idx:
            pad_idx = len(tag2idx)
            tag2idx["<PAD>"] = pad_idx
            idx2tag[pad_idx] = "<PAD>"

        if model_path is None:
            model_path = os.path.join(self.results_dir, "transformer_best")

        self.model = TransformerTagger(
            model_name="xlm-roberta-base",
            tag2idx=tag2idx,
            idx2tag=idx2tag,
        )

        if os.path.exists(model_path):
            self.model.load_model(model_path)
            print(f"Loaded transformer checkpoint: {model_path}")
        else:
            print(f"Warning: No checkpoint at {model_path}. Using untrained model.")

    def load_model(self, checkpoint_path: str = None):
        """Load the appropriate model based on model_type."""
        print(f"Loading {self.model_type} model...")

        if self.model_type == "baseline":
            self.load_baseline()
        elif self.model_type == "crf":
            self.load_crf()
        elif self.model_type == "bilstm":
            self.load_bilstm(checkpoint_path)
        elif self.model_type == "bilstm_crf":
            self.load_bilstm_crf(checkpoint_path)
        elif self.model_type == "transformer":
            self.load_transformer(checkpoint_path)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        print(f"✅ {self.model_type} model loaded and ready.")

    def predict(self, sentence: str) -> List[Tuple[str, str]]:
        """
        Predict POS tags for a raw code-mixed sentence.
        
        Args:
            sentence: Raw text string (e.g., "yeh bohot accha hai bro")
            
        Returns:
            List of (token, predicted_tag) tuples
        """
        tokens = self.tokenize(sentence)
        pseudo_sent = self._create_pseudo_sentence(tokens)

        if self.model_type == "baseline":
            pred_tags = self.model.predict_sentence(tokens)

        elif self.model_type == "crf":
            from src.features import sent2features
            features = sent2features(pseudo_sent)
            pred_tags = self.model.predict([features])[0]

        elif self.model_type in ("bilstm", "bilstm_crf"):
            from src.preprocessing import normalize_token

            # Encode tokens
            norm_tokens = [normalize_token(t) for t in tokens]
            token_ids = torch.tensor(
                [[self.token_vocab.encode(t) for t in norm_tokens]],
                dtype=torch.long
            ).to(self.device)
            lengths = torch.tensor([len(tokens)], dtype=torch.long).to(self.device)

            if self.model_type == "bilstm":
                preds = self.model.predict(token_ids, lengths)
                pred_tags = [self.tag_vocab.decode(p.item()) for p in preds[0][:len(tokens)]]
            else:
                mask = torch.ones(1, len(tokens), dtype=torch.bool).to(self.device)
                paths = self.model.predict(token_ids, lengths, mask)
                pred_tags = [self.tag_vocab.decode(p) for p in paths[0]]

        elif self.model_type == "transformer":
            results = self.model.predict([pseudo_sent])
            pred_tags = results[0]

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        return list(zip(tokens, pred_tags))

    def predict_batch(self, sentences: List[str]) -> List[List[Tuple[str, str]]]:
        """Predict POS tags for multiple sentences."""
        return [self.predict(sent) for sent in sentences]

    @staticmethod
    def format_prediction(prediction: List[Tuple[str, str]]) -> str:
        """Format prediction for pretty-printing."""
        lines = []
        lines.append(f"{'Token':20s} {'POS Tag':10s}")
        lines.append("-" * 32)
        for token, tag in prediction:
            lines.append(f"{token:20s} {tag:10s}")
        return "\n".join(lines)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="POS Tagging Inference for Code-Mixed Text"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        choices=["baseline", "crf", "bilstm", "bilstm_crf", "transformer"],
        help="Model to use for inference",
    )
    parser.add_argument(
        "--sentence", type=str, required=True,
        help="Input sentence to tag",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to data directory",
    )
    parser.add_argument(
        "--results-dir", type=str, default=None,
        help="Path to results directory",
    )
    parser.add_argument(
        "--batch", action="store_true",
        help="Read sentences from stdin (one per line)",
    )

    args = parser.parse_args()

    pipeline = POSInferencePipeline(
        model_type=args.model,
        model_path=args.checkpoint,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
    )
    pipeline.load_model(args.checkpoint)

    if args.batch:
        print("Reading sentences from stdin (Ctrl+D to finish)...")
        sentences = []
        for line in sys.stdin:
            line = line.strip()
            if line:
                sentences.append(line)

        results = pipeline.predict_batch(sentences)
        for sent, preds in zip(sentences, results):
            print(f"\nInput: {sent}")
            print(POSInferencePipeline.format_prediction(preds))
    else:
        print(f"\nInput: {args.sentence}")
        prediction = pipeline.predict(args.sentence)
        print(POSInferencePipeline.format_prediction(prediction))
        print(f"\nTagged: {' '.join(f'{t}/{p}' for t, p in prediction)}")


if __name__ == "__main__":
    main()
