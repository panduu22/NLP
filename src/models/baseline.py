"""
Majority Tag Baseline Model
============================
Assigns the most frequent POS tag observed during training
for each token. Falls back to the global majority tag for
unseen tokens.
"""

from collections import Counter, defaultdict
from typing import List, Tuple, Dict


class MajorityBaseline:
    """
    Baseline POS tagger that assigns majority tags.
    
    Strategy:
    1. For seen tokens: assign the most frequent tag for that token
    2. For unseen tokens: assign the global most frequent tag
    """

    def __init__(self):
        self.token_tag_counts = defaultdict(Counter)
        self.token_majority = {}
        self.global_majority = "NOUN"  # Default fallback
        self.global_counts = Counter()
        self.is_fitted = False

    def fit(self, sentences: List[List[Tuple]]):
        """
        Learn majority tags from training data.
        
        Args:
            sentences: List of sentences, each a list of
                       (token, language_tag, pos_tag) tuples
        """
        for sent in sentences:
            for token, lang, pos in sent:
                token_lower = token.lower()
                self.token_tag_counts[token_lower][pos] += 1
                self.global_counts[pos] += 1

        # Compute per-token majority
        for token, counts in self.token_tag_counts.items():
            self.token_majority[token] = counts.most_common(1)[0][0]

        # Compute global majority
        self.global_majority = self.global_counts.most_common(1)[0][0]

        self.is_fitted = True
        print(f"Baseline fitted on {len(sentences)} sentences")
        print(f"  Vocabulary size: {len(self.token_majority)}")
        print(f"  Global majority tag: {self.global_majority}")
        print(f"  Tag distribution (top 5): {self.global_counts.most_common(5)}")

        return self

    def predict_sentence(self, tokens: List[str]) -> List[str]:
        """Predict POS tags for a single sentence (list of token strings)."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        predictions = []
        for token in tokens:
            token_lower = token.lower()
            if token_lower in self.token_majority:
                predictions.append(self.token_majority[token_lower])
            else:
                predictions.append(self.global_majority)
        return predictions

    def predict(self, sentences: List[List[Tuple]]) -> List[List[str]]:
        """
        Predict POS tags for multiple sentences.
        
        Args:
            sentences: List of sentences (list of tuples)
        
        Returns:
            List of lists of predicted tag strings
        """
        all_preds = []
        for sent in sentences:
            tokens = [t[0] for t in sent]
            preds = self.predict_sentence(tokens)
            all_preds.append(preds)
        return all_preds

    def get_params(self) -> Dict:
        """Return model parameters for documentation."""
        return {
            "model": "MajorityBaseline",
            "vocab_size": len(self.token_majority),
            "global_majority_tag": self.global_majority,
            "strategy": "Per-token majority tag with global fallback",
        }
