"""
Feature Engineering Module
===========================
Feature extraction functions for CRF-based POS tagging
on code-mixed text. Designed for use with sklearn-crfsuite.
"""

import re
from typing import List, Tuple, Dict


def word2features(sent: List[Tuple], i: int) -> Dict:
    """
    Extract features for a single token at position i in a sentence.
    
    Features include:
    - Word identity and shape
    - Prefix/suffix (1-3 chars)
    - Capitalization patterns
    - Digit/punctuation detection
    - Social media markers
    - Character n-grams
    - Context window (±2 words)
    - Language tag (if available)
    - Word length and character composition
    
    Args:
        sent: List of (token, language_tag, pos_tag) tuples
        i: Index of the current token
    
    Returns:
        Dictionary of feature name → feature value
    """
    word = sent[i][0]
    lang = sent[i][1] if len(sent[i]) > 1 else "unk"
    word_lower = word.lower()

    # ── Core word features ──
    features = {
        "bias": 1.0,
        "word.lower()": word_lower,
        "word.length": len(word),
        "word[-1:]": word_lower[-1:] if word_lower else "",
        "word[-2:]": word_lower[-2:] if len(word_lower) >= 2 else word_lower,
        "word[-3:]": word_lower[-3:] if len(word_lower) >= 3 else word_lower,
        "word[:1]": word_lower[:1] if word_lower else "",
        "word[:2]": word_lower[:2] if len(word_lower) >= 2 else word_lower,
        "word[:3]": word_lower[:3] if len(word_lower) >= 3 else word_lower,
    }

    # ── Capitalization features ──
    features.update({
        "word.isupper()": word.isupper(),
        "word.istitle()": word.istitle(),
        "word.islower()": word.islower(),
        "word.has_mixed_case": not word.isupper() and not word.islower() and word.isalpha(),
    })

    # ── Character type features ──
    features.update({
        "word.isdigit()": word.isdigit(),
        "word.isalpha()": word.isalpha(),
        "word.isalnum()": word.isalnum(),
        "word.has_digit": bool(re.search(r'\d', word)),
        "word.has_hyphen": "-" in word,
        "word.has_apostrophe": "'" in word,
    })

    # ── Social media features ──
    features.update({
        "word.is_mention": word.startswith("@"),
        "word.is_hashtag": word.startswith("#"),
        "word.is_url": bool(re.match(r'https?://', word)),
        "word.is_emoji": bool(re.match(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF'
                                       r'\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF'
                                       r'\U00002702-\U000027B0\U0000FE00-\U0000FE0F]', word)),
    })

    # ── Punctuation features ──
    features.update({
        "word.is_punct": bool(re.match(r'^[^\w\s]+$', word)),
        "word.is_period": word == ".",
        "word.is_comma": word == ",",
        "word.is_question": word.endswith("?"),
        "word.is_exclaim": word.endswith("!"),
    })

    # ── Language tag ──
    features["word.lang"] = lang

    # ── Vowel ratio (helps distinguish Hindi transliteration) ──
    if word.isalpha() and len(word) > 0:
        vowels = sum(1 for c in word_lower if c in "aeiou")
        features["word.vowel_ratio"] = round(vowels / len(word), 2)
        # Hindi transliteration often has specific patterns
        features["word.has_aa"] = "aa" in word_lower
        features["word.has_ee"] = "ee" in word_lower
        features["word.has_oo"] = "oo" in word_lower
        features["word.ends_with_a"] = word_lower.endswith("a")
        features["word.ends_with_i"] = word_lower.endswith("i")
        features["word.ends_with_e"] = word_lower.endswith("e")
    else:
        features["word.vowel_ratio"] = 0.0
        features["word.has_aa"] = False
        features["word.has_ee"] = False
        features["word.has_oo"] = False
        features["word.ends_with_a"] = False
        features["word.ends_with_i"] = False
        features["word.ends_with_e"] = False

    # ── Character bigrams (first 3) ──
    if len(word_lower) >= 2:
        for j in range(min(3, len(word_lower) - 1)):
            features[f"word.bigram_{j}"] = word_lower[j:j + 2]

    # ── Context window: Previous word (i-1) ──
    if i > 0:
        word1 = sent[i - 1][0]
        lang1 = sent[i - 1][1] if len(sent[i - 1]) > 1 else "unk"
        features.update({
            "-1:word.lower()": word1.lower(),
            "-1:word.istitle()": word1.istitle(),
            "-1:word.isupper()": word1.isupper(),
            "-1:word.isdigit()": word1.isdigit(),
            "-1:word.lang": lang1,
            "-1:word[-3:]": word1.lower()[-3:] if len(word1) >= 3 else word1.lower(),
            "-1:word[:3]": word1.lower()[:3] if len(word1) >= 3 else word1.lower(),
            # Language switch detection
            "-1:lang_switch": lang != lang1 and lang != "univ" and lang1 != "univ",
        })
    else:
        features["BOS"] = True  # Beginning of Sentence

    # ── Context window: Next word (i+1) ──
    if i < len(sent) - 1:
        word1 = sent[i + 1][0]
        lang1 = sent[i + 1][1] if len(sent[i + 1]) > 1 else "unk"
        features.update({
            "+1:word.lower()": word1.lower(),
            "+1:word.istitle()": word1.istitle(),
            "+1:word.isupper()": word1.isupper(),
            "+1:word.isdigit()": word1.isdigit(),
            "+1:word.lang": lang1,
            "+1:word[-3:]": word1.lower()[-3:] if len(word1) >= 3 else word1.lower(),
            "+1:word[:3]": word1.lower()[:3] if len(word1) >= 3 else word1.lower(),
            "+1:lang_switch": lang != lang1 and lang != "univ" and lang1 != "univ",
        })
    else:
        features["EOS"] = True  # End of Sentence

    # ── Extended context: i-2 ──
    if i > 1:
        word2 = sent[i - 2][0]
        features.update({
            "-2:word.lower()": word2.lower(),
            "-2:word.istitle()": word2.istitle(),
        })

    # ── Extended context: i+2 ──
    if i < len(sent) - 2:
        word2 = sent[i + 2][0]
        features.update({
            "+2:word.lower()": word2.lower(),
            "+2:word.istitle()": word2.istitle(),
        })

    return features


def sent2features(sent: List[Tuple]) -> List[Dict]:
    """Extract features for all tokens in a sentence."""
    return [word2features(sent, i) for i in range(len(sent))]


def sent2labels(sent: List[Tuple]) -> List[str]:
    """Extract POS tag labels for all tokens in a sentence."""
    return [t[2] for t in sent]


def sent2tokens(sent: List[Tuple]) -> List[str]:
    """Extract raw tokens from a sentence."""
    return [t[0] for t in sent]


def extract_features_for_dataset(sentences: List[List[Tuple]]):
    """
    Extract features and labels for an entire dataset.
    
    Returns:
        X: List of List of feature dicts
        y: List of List of tag strings
    """
    X = [sent2features(s) for s in sentences]
    y = [sent2labels(s) for s in sentences]
    return X, y


# ─── Feature Analysis ────────────────────────────────────────────────────────

def analyze_features(sentences: List[List[Tuple]], sample_size: int = 5):
    """Print feature analysis for sample sentences."""
    print("=" * 60)
    print("Feature Analysis")
    print("=" * 60)

    for idx, sent in enumerate(sentences[:sample_size]):
        print(f"\nSentence {idx + 1}: {' '.join(sent2tokens(sent))}")
        print("-" * 40)

        features = sent2features(sent)
        labels = sent2labels(sent)

        for i, (feat, label) in enumerate(zip(features, labels)):
            token = sent[i][0]
            n_features = len(feat)
            # Show key features
            lang = feat.get("word.lang", "?")
            is_switch = feat.get("-1:lang_switch", False) or feat.get("+1:lang_switch", False)
            switch_marker = " ⟷" if is_switch else ""
            print(f"  {token:15s} → {label:6s} [{lang}]{switch_marker} ({n_features} features)")


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.preprocessing import load_conll_data

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    train_file = os.path.join(data_dir, "hi_en_train.conll")

    if os.path.exists(train_file):
        sentences = load_conll_data(train_file)
        analyze_features(sentences, sample_size=3)

        # Feature extraction benchmark
        import time
        start = time.time()
        X, y = extract_features_for_dataset(sentences)
        elapsed = time.time() - start
        print(f"\nExtracted features for {len(X)} sentences in {elapsed:.2f}s")
        print(f"Average features per token: {sum(len(f) for s in X for f in s) / sum(len(s) for s in X):.0f}")
