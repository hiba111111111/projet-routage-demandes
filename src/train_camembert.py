"""Fine-tuning de camembert-base pour le routage des demandes étudiantes.

Le modèle pré-entraîné français est adapté à la classification en 5 catégories
sur le jeu d'entraînement, suivi sur le jeu de validation (meilleure époque
retenue), puis évalué une seule fois sur le jeu de test.

Particularité de l'environnement : le paquet `sentencepiece` ne peut pas être
chargé (DLL bloquée par la stratégie de contrôle d'application Windows). Le
dépôt `camembert-base` fournit un `tokenizer.json`, on charge donc
directement `PreTrainedTokenizerFast`, qui s'appuie sur `tokenizers` (Rust) et
donne exactement la même tokenisation.

Sorties :
    figures/confusion_matrix_camembert.png       matrice de confusion normalisée
    reports/classification_report_camembert.txt  rapport de classification
    reports/metriques_camembert.json             métriques et configuration
    models/camembert/                            modèle + tokenizer sauvegardés

Usage :
    python src/train_camembert.py
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib

matplotlib.use("Agg")  # script exécutable sans écran

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    PreTrainedTokenizerFast,
    get_linear_schedule_with_warmup,
)

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------

SEED = 42
MODEL_NAME = "camembert-base"
TEXT_COLUMN = "texte"
TARGET_COLUMN = "categorie"

CATEGORIES = ["administratif", "pedagogique", "technique", "financier", "autre"]
LABEL_TO_ID = {category: index for index, category in enumerate(CATEGORIES)}
ID_TO_LABEL = {index: category for category, index in LABEL_TO_ID.items()}

MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
EARLY_STOPPING_PATIENCE = 2  # époques sans amélioration avant arrêt

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models" / "camembert"

FIGURE_PATH = FIG_DIR / "confusion_matrix_camembert.png"
REPORT_PATH = REPORT_DIR / "classification_report_camembert.txt"
METRICS_PATH = REPORT_DIR / "metriques_camembert.json"
BASELINE_METRICS_PATH = REPORT_DIR / "metriques_baseline.json"


# ---------------------------------------------------------------------------
# Reproductibilité et données
# ---------------------------------------------------------------------------


def set_seed(seed: int = SEED) -> None:
    """Fixe toutes les graines : Python, NumPy et PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_splits() -> dict[str, pd.DataFrame]:
    """Charge les trois découpages produits par src/generate_dataset.py."""
    splits: dict[str, pd.DataFrame] = {}
    for name in ("train", "val", "test"):
        path = PROCESSED_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} introuvable : lancer d'abord `python src/generate_dataset.py`."
            )
        frame = pd.read_csv(path)
        missing = {TEXT_COLUMN, TARGET_COLUMN} - set(frame.columns)
        if missing:
            raise ValueError(f"Colonnes absentes de {path} : {sorted(missing)}")
        splits[name] = frame
    return splits


class MessageDataset(Dataset):
    """Texte brut + étiquette ; la tokenisation se fait par lot (padding dynamique)."""

    def __init__(self, texts: pd.Series, labels: pd.Series) -> None:
        self.texts = [str(text) for text in texts]
        self.label_ids = [LABEL_TO_ID[label] for label in labels]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict:
        return {"text": self.texts[index], "labels": self.label_ids[index]}


def build_collate_fn(tokenizer: PreTrainedTokenizerFast):
    """Tokenise un lot de messages avec un padding à la longueur du lot."""

    def collate(batch: list[dict]) -> dict:
        encoding = tokenizer(
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoding["labels"] = torch.tensor(
            [item["labels"] for item in batch], dtype=torch.long
        )
        return encoding

    return collate


# ---------------------------------------------------------------------------
# Entraînement et prédiction
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
) -> float:
    """Une passe sur le jeu d'entraînement, retourne la perte moyenne."""
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def predict(
    model: AutoModelForSequenceClassification, loader: DataLoader, device: torch.device
) -> list[str]:
    """Prédit les catégories et les renvoie sous forme de libellés."""
    model.eval()
    predictions: list[int] = []
    for batch in loader:
        inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
        logits = model(**inputs).logits
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    return [ID_TO_LABEL[prediction] for prediction in predictions]


def compute_metrics(y_true: pd.Series, y_pred: list[str]) -> dict:
    """Accuracy et moyennes macro de precision, rappel et F1 + rapport détaillé."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "report": classification_report(
            y_true,
            y_pred,
            labels=CATEGORIES,
            target_names=CATEGORIES,
            digits=3,
            zero_division=0,
        ),
    }


def plot_confusion_matrix(y_true: pd.Series, y_pred: list[str], accuracy: float) -> Path:
    """Matrice de confusion normalisée par classe réelle, exportée en 300 dpi."""
    matrix = confusion_matrix(y_true, y_pred, labels=CATEGORIES, normalize="true")

    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="Greens",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Proportion de la classe réelle"},
        xticklabels=CATEGORIES,
        yticklabels=CATEGORIES,
        ax=ax,
    )
    ax.set_title(
        f"Matrice de confusion normalisée - camembert-base\n(accuracy test = {accuracy:.3f})"
    )
    ax.set_xlabel("Catégorie prédite")
    ax.set_ylabel("Catégorie réelle")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return FIGURE_PATH


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------


def main() -> None:
    set_seed()
    FIG_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Modèle        : {MODEL_NAME}")
    print(f"Périphérique  : {device}")

    splits = load_splits()
    X_train, y_train = splits["train"][TEXT_COLUMN], splits["train"][TARGET_COLUMN]
    X_val, y_val = splits["val"][TEXT_COLUMN], splits["val"][TARGET_COLUMN]
    X_test, y_test = splits["test"][TEXT_COLUMN], splits["test"][TARGET_COLUMN]
    print(f"Corpus        : train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    tokenizer = PreTrainedTokenizerFast.from_pretrained(MODEL_NAME)
    # Le tokenizer rapide chargé depuis tokenizer.json n'hérite pas du pad_token
    # déclaré par la classe lente : on le fixe explicitement (<pad>, id 1).
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<pad>"

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(CATEGORIES)
    ).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id

    collate = build_collate_fn(tokenizer)
    train_loader = DataLoader(
        MessageDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(
        MessageDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate
    )
    test_loader = DataLoader(
        MessageDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    history: list[dict] = []
    start_time = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        val_predictions = predict(model, val_loader, device)
        val_f1 = f1_score(y_val, val_predictions, average="macro", zero_division=0)
        epoch_seconds = time.perf_counter() - epoch_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_f1_macro": round(float(val_f1), 4),
                "seconds": round(epoch_seconds, 1),
            }
        )
        print(
            f"Époque {epoch}/{EPOCHS} : loss={train_loss:.4f} "
            f"F1-macro val={val_f1:.3f} ({epoch_seconds:.1f} s)"
        )

        if val_f1 > best_f1:
            best_f1 = float(val_f1)
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(
                    f"Arrêt anticipé : aucune amélioration depuis "
                    f"{EARLY_STOPPING_PATIENCE} époques."
                )
                break

    training_seconds = time.perf_counter() - start_time

    if best_state is not None:
        model.load_state_dict(best_state)

    val_metrics = compute_metrics(y_val, predict(model, val_loader, device))
    test_predictions = predict(model, test_loader, device)
    test_metrics = compute_metrics(y_test, test_predictions)

    print()
    print(f">>> Meilleure époque : {best_epoch} (F1-macro val = {best_f1:.3f})")
    print("=== Évaluation sur le jeu de test ===")
    print(f"Accuracy        : {test_metrics['accuracy']:.3f}")
    print(f"Precision macro : {test_metrics['precision_macro']:.3f}")
    print(f"Recall macro    : {test_metrics['recall_macro']:.3f}")
    print(f"F1-macro        : {test_metrics['f1_macro']:.3f}")
    print()
    print(test_metrics["report"])

    figure_path = plot_confusion_matrix(
        y_test, test_predictions, test_metrics["accuracy"]
    )
    print(f"Matrice de confusion : {figure_path.relative_to(ROOT)}")

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    baseline_f1 = None
    if BASELINE_METRICS_PATH.exists():
        baseline = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))
        baseline_name = baseline.get("best_model", "")
        baseline_f1 = baseline.get("models", {}).get(baseline_name, {}).get(
            "test", {}
        ).get("f1_macro")
        if baseline_f1 is not None:
            print()
            print(f"Comparaison baseline ({baseline_name}) : F1-macro test = {baseline_f1:.3f}")
            print(
                f"Écart CamemBERT - baseline : {test_metrics['f1_macro'] - baseline_f1:+.3f}"
            )

    report_lines = [
        "=" * 62,
        "Fine-tuning camembert-base - routage des demandes EMSI",
        "=" * 62,
        f"Modèle de base : {MODEL_NAME}",
        f"Périphérique : {device}",
        f"Configuration : max {EPOCHS} époques (patience {EARLY_STOPPING_PATIENCE}), "
        f"batch={BATCH_SIZE}, lr={LEARNING_RATE}, max_length={MAX_LENGTH}",
        f"Meilleure époque : {best_epoch}/{EPOCHS} (F1-macro val = {best_f1:.3f})",
        f"Durée d'entraînement : {training_seconds:.1f} s",
        "",
        "--- Suivi de validation ---",
    ]
    report_lines.extend(
        f"époque {entry['epoch']} : loss={entry['train_loss']} "
        f"F1-macro={entry['val_f1_macro']} ({entry['seconds']} s)"
        for entry in history
    )
    report_lines.extend(
        [
            "",
            "--- Métriques de test ---",
            f"Accuracy        : {test_metrics['accuracy']:.3f}",
            f"Precision macro : {test_metrics['precision_macro']:.3f}",
            f"Recall macro    : {test_metrics['recall_macro']:.3f}",
            f"F1-macro        : {test_metrics['f1_macro']:.3f}",
            "",
            test_metrics["report"],
        ]
    )
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")

    metrics_payload = {
        "model": MODEL_NAME,
        "seed": SEED,
        "device": str(device),
        "config": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_length": MAX_LENGTH,
        },
        "best_epoch": best_epoch,
        "training_seconds": round(training_seconds, 1),
        "history": history,
        "validation": {key: value for key, value in val_metrics.items() if key != "report"},
        "test": {key: value for key, value in test_metrics.items() if key != "report"},
        "baseline_f1_macro_test": baseline_f1,
    }
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Rapport texte  : {REPORT_PATH.relative_to(ROOT)}")
    print(f"Métriques JSON : {METRICS_PATH.relative_to(ROOT)}")
    print(f"Modèle sauvegardé : {MODEL_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
