"""
Unified Training Script
========================
Train and evaluate all POS tagging models from a single entry point.
Supports: baseline, crf, bilstm, bilstm_crf, transformer.

Usage:
    python src/train.py --model baseline
    python src/train.py --model crf --tune
    python src/train.py --model bilstm --epochs 20
    python src/train.py --model bilstm_crf --epochs 20
    python src/train.py --model transformer --epochs 5
    python src/train.py --model all
"""

import os
import sys
import json
import time
import random
import argparse
from typing import Dict, List, Tuple

import numpy as np
import torch

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import (
    load_all_splits, normalize_sentences, build_vocabularies,
    create_dataloaders, get_tokens_and_tags, PAD_IDX,
)
from src.features import extract_features_for_dataset
from src.evaluate import (
    compute_metrics, per_tag_report, plot_confusion_matrix,
    error_analysis, compare_models, plot_training_curves,
    plot_model_comparison_bar,
)


# ─── Reproducibility ─────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─── Device Selection ─────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """Auto-detect best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


# ─── Baseline Training ───────────────────────────────────────────────────────

def train_baseline(train_sents, test_sents, results_dir) -> Dict:
    """Train and evaluate majority tag baseline."""
    from src.models.baseline import MajorityBaseline

    print("\n" + "=" * 60)
    print("Training: Majority Tag Baseline")
    print("=" * 60)

    model = MajorityBaseline()
    model.fit(train_sents)

    # Predict
    y_pred = model.predict(test_sents)
    _, y_true = get_tokens_and_tags(test_sents)

    # Evaluate
    metrics = compute_metrics(y_true, y_pred)
    report = per_tag_report(y_true, y_pred)

    # Confusion matrix
    plot_confusion_matrix(
        y_true, y_pred,
        save_path=os.path.join(results_dir, "confusion_baseline.png"),
        title="Baseline — Confusion Matrix",
    )

    # Error analysis
    error_analysis(
        y_true, y_pred, test_sents,
        save_path=os.path.join(results_dir, "errors_baseline.json"),
    )

    return metrics


# ─── CRF Training ────────────────────────────────────────────────────────────

def train_crf(train_sents, val_sents, test_sents, results_dir,
              tune: bool = False) -> Dict:
    """Train and evaluate CRF model."""
    from src.models.crf_model import CRFTagger

    print("\n" + "=" * 60)
    print("Training: Conditional Random Fields (CRF)")
    print("=" * 60)

    # Extract features
    print("Extracting features...")
    X_train, y_train = extract_features_for_dataset(train_sents)
    X_val, y_val = extract_features_for_dataset(val_sents)
    X_test, y_test = extract_features_for_dataset(test_sents)
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Initialize model
    model = CRFTagger(c1=0.1, c2=0.1, max_iterations=100)

    if tune:
        # Hyperparameter tuning
        tune_results = model.tune_hyperparameters(
            X_train, y_train, n_iter=20, cv=3
        )
        print(f"Best params: {tune_results['best_params']}")
    else:
        model.fit(X_train, y_train)

    # Evaluate
    eval_results = model.evaluate(X_test, y_test)
    y_pred = eval_results["y_pred"]

    metrics = compute_metrics(y_test, y_pred)
    report = per_tag_report(y_test, y_pred)

    # Confusion matrix
    plot_confusion_matrix(
        y_test, y_pred,
        save_path=os.path.join(results_dir, "confusion_crf.png"),
        title="CRF — Confusion Matrix",
    )

    # Error analysis
    error_analysis(
        y_test, y_pred, test_sents,
        save_path=os.path.join(results_dir, "errors_crf.json"),
    )

    # Feature importance
    try:
        top_features = model.get_top_features(n=10)
        with open(os.path.join(results_dir, "crf_top_features.json"), "w") as f:
            json.dump({k: [(f, round(w, 4)) for f, w in v]
                       for k, v in top_features.items()}, f, indent=2)
    except Exception as e:
        print(f"  Could not extract feature importance: {e}")

    return metrics


# ─── BiLSTM Training ─────────────────────────────────────────────────────────

def train_bilstm(train_sents, val_sents, test_sents,
                 token_vocab, tag_vocab, results_dir,
                 epochs: int = 20, batch_size: int = 64,
                 lr: float = 0.001, patience: int = 5) -> Dict:
    """Train and evaluate BiLSTM model."""
    from src.models.bilstm import BiLSTMTagger

    print("\n" + "=" * 60)
    print("Training: BiLSTM")
    print("=" * 60)

    device = get_device()

    # Create data loaders
    loaders = create_dataloaders(
        train_sents, val_sents, test_sents,
        token_vocab, tag_vocab, batch_size=batch_size,
    )

    # Initialize model
    model = BiLSTMTagger(
        vocab_size=len(token_vocab),
        tagset_size=len(tag_vocab),
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.5,
        pad_idx=PAD_IDX,
    ).to(device)

    print(f"Model params: {model.get_params()}")

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    # Training loop
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None

    for epoch in range(epochs):
        # ── Train ──
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0

        for token_ids, tag_ids, lengths, mask in loaders["train"]:
            token_ids = token_ids.to(device)
            tag_ids = tag_ids.to(device)
            lengths = lengths.to(device)
            mask = mask.to(device)

            optimizer.zero_grad()
            logits = model(token_ids, lengths)
            loss = model.compute_loss(logits, tag_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            epoch_loss += loss.item()

            # Accuracy
            preds = logits.argmax(dim=-1)
            mask_flat = mask.view(-1)
            correct += ((preds.view(-1) == tag_ids.view(-1)) & mask_flat).sum().item()
            total += mask_flat.sum().item()

        train_loss = epoch_loss / len(loaders["train"])
        train_acc = correct / max(total, 1)

        # ── Validate ──
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for token_ids, tag_ids, lengths, mask in loaders["val"]:
                token_ids = token_ids.to(device)
                tag_ids = tag_ids.to(device)
                lengths = lengths.to(device)
                mask = mask.to(device)

                logits = model(token_ids, lengths)
                loss = model.compute_loss(logits, tag_ids)
                val_loss += loss.item()

                preds = logits.argmax(dim=-1)
                mask_flat = mask.view(-1)
                val_correct += ((preds.view(-1) == tag_ids.view(-1)) & mask_flat).sum().item()
                val_total += mask_flat.sum().item()

        val_loss = val_loss / len(loaders["val"])
        val_acc = val_correct / max(val_total, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)
        torch.save(best_model_state,
                    os.path.join(results_dir, "bilstm_best.pt"))

    # Plot training curves
    plot_training_curves(
        history, model_name="BiLSTM",
        save_path=os.path.join(results_dir, "training_bilstm.png"),
    )

    # Evaluate on test set
    model.eval()
    all_preds = []
    all_true = []

    with torch.no_grad():
        for token_ids, tag_ids, lengths, mask in loaders["test"]:
            token_ids = token_ids.to(device)
            lengths = lengths.to(device)

            preds = model.predict(token_ids, lengths)

            for i in range(len(lengths)):
                seq_len = lengths[i].item()
                pred_tags = [tag_vocab.decode(p.item()) for p in preds[i][:seq_len]]
                true_tags = [tag_vocab.decode(t.item()) for t in tag_ids[i][:seq_len]]
                all_preds.append(pred_tags)
                all_true.append(true_tags)

    metrics = compute_metrics(all_true, all_preds)
    per_tag_report(all_true, all_preds)

    plot_confusion_matrix(
        all_true, all_preds,
        save_path=os.path.join(results_dir, "confusion_bilstm.png"),
        title="BiLSTM — Confusion Matrix",
    )

    error_analysis(
        all_true, all_preds, test_sents,
        save_path=os.path.join(results_dir, "errors_bilstm.json"),
    )

    return metrics


# ─── BiLSTM-CRF Training ─────────────────────────────────────────────────────

def train_bilstm_crf(train_sents, val_sents, test_sents,
                     token_vocab, tag_vocab, results_dir,
                     epochs: int = 20, batch_size: int = 64,
                     lr: float = 0.001, patience: int = 5) -> Dict:
    """Train and evaluate BiLSTM-CRF model."""
    from src.models.bilstm_crf import BiLSTMCRF

    print("\n" + "=" * 60)
    print("Training: BiLSTM-CRF")
    print("=" * 60)

    device = get_device()

    loaders = create_dataloaders(
        train_sents, val_sents, test_sents,
        token_vocab, tag_vocab, batch_size=batch_size,
    )

    model = BiLSTMCRF(
        vocab_size=len(token_vocab),
        tagset_size=len(tag_vocab),
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.5,
        pad_idx=PAD_IDX,
    ).to(device)

    print(f"Model params: {model.get_params()}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None

    for epoch in range(epochs):
        # ── Train ──
        model.train()
        epoch_loss = 0

        for token_ids, tag_ids, lengths, mask in loaders["train"]:
            token_ids = token_ids.to(device)
            tag_ids = tag_ids.to(device)
            lengths = lengths.to(device)
            mask = mask.to(device)

            optimizer.zero_grad()
            loss = model.compute_loss(token_ids, tag_ids, lengths, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            epoch_loss += loss.item()

        train_loss = epoch_loss / len(loaders["train"])

        # ── Validate ──
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for token_ids, tag_ids, lengths, mask in loaders["val"]:
                token_ids = token_ids.to(device)
                tag_ids = tag_ids.to(device)
                lengths = lengths.to(device)
                mask = mask.to(device)

                loss = model.compute_loss(token_ids, tag_ids, lengths, mask)
                val_loss += loss.item()

                # Decode for accuracy
                best_paths = model.predict(token_ids, lengths, mask)
                for i, path in enumerate(best_paths):
                    seq_len = lengths[i].item()
                    true_seq = tag_ids[i][:seq_len].cpu().tolist()
                    for p, t in zip(path[:seq_len], true_seq[:seq_len]):
                        if t != PAD_IDX:
                            val_total += 1
                            if p == t:
                                val_correct += 1

        val_loss = val_loss / max(len(loaders["val"]), 1)
        val_acc = val_correct / max(val_total, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(0.0)  # Dummy to avoid plotting error
        history["val_accuracy"].append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}")

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    if best_model_state:
        model.load_state_dict(best_model_state)
        torch.save(best_model_state,
                    os.path.join(results_dir, "bilstm_crf_best.pt"))

    plot_training_curves(
        history, model_name="BiLSTM-CRF",
        save_path=os.path.join(results_dir, "training_bilstm_crf.png"),
    )

    # Evaluate on test
    model.eval()
    all_preds = []
    all_true = []

    with torch.no_grad():
        for token_ids, tag_ids, lengths, mask in loaders["test"]:
            token_ids = token_ids.to(device)
            lengths = lengths.to(device)
            mask = mask.to(device)

            best_paths = model.predict(token_ids, lengths, mask)
            for i, path in enumerate(best_paths):
                seq_len = lengths[i].item()
                pred_tags = [tag_vocab.decode(p) for p in path[:seq_len]]
                true_tags = [tag_vocab.decode(t.item()) for t in tag_ids[i][:seq_len]]
                all_preds.append(pred_tags)
                all_true.append(true_tags)

    metrics = compute_metrics(all_true, all_preds)
    per_tag_report(all_true, all_preds)

    plot_confusion_matrix(
        all_true, all_preds,
        save_path=os.path.join(results_dir, "confusion_bilstm_crf.png"),
        title="BiLSTM-CRF — Confusion Matrix",
    )

    error_analysis(
        all_true, all_preds, test_sents,
        save_path=os.path.join(results_dir, "errors_bilstm_crf.json"),
    )

    return metrics


# ─── Transformer Training ────────────────────────────────────────────────────

def train_transformer(train_sents, val_sents, test_sents,
                      tag_vocab, results_dir,
                      model_name: str = "xlm-roberta-base",
                      epochs: int = 5, batch_size: int = 16,
                      lr: float = 2e-5, patience: int = 3) -> Dict:
    """Train and evaluate transformer model."""
    from src.models.transformer import TransformerTagger

    print("\n" + "=" * 60)
    print(f"Training: Transformer ({model_name})")
    print("=" * 60)

    # Build tag mappings (excluding specials for transformer)
    tag2idx = {}
    idx2tag = {}
    for tag, idx in tag_vocab.token2idx.items():
        if tag != "<PAD>":
            new_idx = len(tag2idx)
            tag2idx[tag] = new_idx
            idx2tag[new_idx] = tag
    # Keep PAD mapping for alignment
    if "<PAD>" not in tag2idx:
        pad_new_idx = len(tag2idx)
        tag2idx["<PAD>"] = pad_new_idx
        idx2tag[pad_new_idx] = "<PAD>"

    model = TransformerTagger(
        model_name=model_name,
        tag2idx=tag2idx,
        idx2tag=idx2tag,
        max_length=128,
    )

    print(f"Model params: {model.get_params()}")

    save_path = os.path.join(results_dir, "transformer_best")
    history = model.train_model(
        train_sents, val_sents,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        patience=patience,
        save_path=save_path,
    )

    plot_training_curves(
        history, model_name=f"Transformer ({model_name})",
        save_path=os.path.join(results_dir, "training_transformer.png"),
    )

    # Evaluate on test
    y_pred = model.predict(test_sents)
    _, y_true = get_tokens_and_tags(test_sents)

    metrics = compute_metrics(y_true, y_pred)
    per_tag_report(y_true, y_pred)

    plot_confusion_matrix(
        y_true, y_pred,
        save_path=os.path.join(results_dir, "confusion_transformer.png"),
        title=f"Transformer ({model_name}) — Confusion Matrix",
    )

    error_analysis(
        y_true, y_pred, test_sents,
        save_path=os.path.join(results_dir, "errors_transformer.json"),
    )

    return metrics


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train POS tagging models for code-mixed text"
    )
    parser.add_argument(
        "--model", type=str, default="all",
        choices=["baseline", "crf", "bilstm", "bilstm_crf", "transformer", "all"],
        help="Model to train",
    )
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Path to data directory")
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Path to results directory")
    parser.add_argument("--epochs", type=int, default=15,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate")
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--tune", action="store_true",
                        help="Enable hyperparameter tuning (CRF)")
    parser.add_argument("--transformer-name", type=str,
                        default="xlm-roberta-base",
                        help="Pretrained transformer model name")
    parser.add_argument("--transformer-epochs", type=int, default=5,
                        help="Epochs for transformer training")
    parser.add_argument("--transformer-lr", type=float, default=2e-5,
                        help="Learning rate for transformer")

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Paths
    if args.data_dir is None:
        args.data_dir = os.path.join(PROJECT_ROOT, "data")
    if args.results_dir is None:
        args.results_dir = os.path.join(PROJECT_ROOT, "results")

    os.makedirs(args.results_dir, exist_ok=True)

    # Load data
    print("Loading data...")
    splits = load_all_splits(args.data_dir)
    train_sents = splits["train"]
    val_sents = splits["val"]
    test_sents = splits["test"]

    # Normalize
    train_sents_norm = normalize_sentences(train_sents)
    val_sents_norm = normalize_sentences(val_sents)
    test_sents_norm = normalize_sentences(test_sents)

    # Build vocabularies
    print("\nBuilding vocabularies...")
    token_vocab, tag_vocab = build_vocabularies(train_sents_norm)

    # Results storage
    all_results = {}

    # ── Train selected model(s) ──
    models_to_train = []
    if args.model == "all":
        models_to_train = ["baseline", "crf", "bilstm", "bilstm_crf", "transformer"]
    else:
        models_to_train = [args.model]

    start_time = time.time()

    for model_name in models_to_train:
        model_start = time.time()

        try:
            if model_name == "baseline":
                metrics = train_baseline(train_sents, test_sents, args.results_dir)

            elif model_name == "crf":
                metrics = train_crf(
                    train_sents, val_sents, test_sents,
                    args.results_dir, tune=args.tune,
                )

            elif model_name == "bilstm":
                metrics = train_bilstm(
                    train_sents_norm, val_sents_norm, test_sents_norm,
                    token_vocab, tag_vocab, args.results_dir,
                    epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, patience=args.patience,
                )

            elif model_name == "bilstm_crf":
                metrics = train_bilstm_crf(
                    train_sents_norm, val_sents_norm, test_sents_norm,
                    token_vocab, tag_vocab, args.results_dir,
                    epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, patience=args.patience,
                )

            elif model_name == "transformer":
                metrics = train_transformer(
                    train_sents, val_sents, test_sents,
                    tag_vocab, args.results_dir,
                    model_name=args.transformer_name,
                    epochs=args.transformer_epochs,
                    batch_size=16,
                    lr=args.transformer_lr,
                    patience=args.patience,
                )

            model_time = time.time() - model_start
            metrics["training_time_seconds"] = round(model_time, 2)
            all_results[model_name] = metrics
            print(f"\n✅ {model_name} completed in {model_time:.1f}s")

        except Exception as e:
            print(f"\n❌ {model_name} failed: {e}")
            import traceback
            traceback.print_exc()
            all_results[model_name] = {"error": str(e)}

    total_time = time.time() - start_time

    # ── Comparison ──
    valid_results = {k: v for k, v in all_results.items() if "error" not in v}
    if len(valid_results) > 1:
        compare_models(valid_results,
                       save_path=os.path.join(args.results_dir, "comparison.txt"))
        plot_model_comparison_bar(
            valid_results,
            save_path=os.path.join(args.results_dir, "comparison_chart.png"),
        )

    # Save all results
    results_file = os.path.join(args.results_dir, "all_results.json")
    with open(results_file, "w") as f:
        serializable = {}
        for k, v in all_results.items():
            serializable[k] = {
                kk: round(vv, 4) if isinstance(vv, float) else vv
                for kk, vv in v.items()
                if kk not in ("y_pred",)  # Skip large arrays
            }
        json.dump(serializable, f, indent=2)

    print(f"\n{'='*60}")
    print(f"All training complete in {total_time:.1f}s")
    print(f"Results saved to: {args.results_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
