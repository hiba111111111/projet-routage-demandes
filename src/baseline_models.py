"""Baseline TF-IDF + modèles linéaires pour le routage des demandes étudiantes.

Deux classifieurs sont comparés sur la même représentation TF-IDF :
LogisticRegression et LinearSVC. L'hyperparamètre C est choisi par validation
croisée stratifiée (5 plis) sur le jeu d'entraînement ; le modèle retenu est
ensuite évalué sur le jeu de test, puis sa matrice de confusion normalisée est
exportée en haute résolution.

Sorties :
    figures/confusion_matrix_baseline.png        matrice de confusion normalisée
    reports/classification_report_baseline.txt   rapports de classification
    reports/metriques_baseline.json              métriques et hyperparamètres

Usage :
    python src/baseline_models.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage interactif : script exécutable sans écran

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------

SEED = 42
TEXT_COLUMN = "texte"
TARGET_COLUMN = "categorie"

# Ordre fixe des classes, utilisé pour les rapports et la matrice de confusion.
CATEGORIES = ["administratif", "pedagogique", "technique", "financier", "autre"]

C_VALUES = [0.1, 1.0, 10.0]

# Mots-outils français : scikit-learn 1.9 ne propose plus de liste intégrée pour
# le français, on embarque donc une liste courte et déterministe (accents et
# formes sans accent, car le corpus contient les deux).
FRENCH_STOP_WORDS = [
    "a",
    "au",
    "aux",
    "avec",
    "ce",
    "ces",
    "cet",
    "cette",
    "dans",
    "de",
    "des",
    "du",
    "elle",
    "en",
    "et",
    "eux",
    "il",
    "je",
    "la",
    "le",
    "les",
    "leur",
    "lui",
    "ma",
    "mais",
    "me",
    "meme",
    "même",
    "mes",
    "moi",
    "mon",
    "ne",
    "nos",
    "notre",
    "nous",
    "on",
    "ou",
    "par",
    "pas",
    "pour",
    "qu",
    "que",
    "qui",
    "sa",
    "se",
    "ses",
    "son",
    "sur",
    "ta",
    "te",
    "tes",
    "toi",
    "ton",
    "tu",
    "un",
    "une",
    "vos",
    "votre",
    "vous",
    "ete",
    "été",
    "etes",
    "êtes",
    "etre",
    "être",
    "suis",
    "es",
    "est",
    "sommes",
    "sont",
    "sera",
    "seront",
    "ai",
    "as",
    "ont",
    "avait",
    "avoir",
    "eu",
    "fais",
    "fait",
    "faire",
    "faut",
    "peux",
    "peut",
    "pouvez",
    "pouvons",
    "veux",
    "veut",
    "voulez",
    "voudrais",
    "souhaite",
    "souhaiterais",
    "dois",
    "doit",
    "devez",
    "savoir",
    "sais",
    "sait",
    "comment",
    "pourquoi",
    "quand",
    "combien",
    "quel",
    "quelle",
    "quels",
    "quelles",
    "quelques",
    "tout",
    "tous",
    "toute",
    "toutes",
    "tres",
    "très",
    "trop",
    "plus",
    "moins",
    "bien",
    "aussi",
    "alors",
    "encore",
    "deja",
    "déjà",
    "toujours",
    "jamais",
    "rien",
    "non",
    "oui",
    "si",
    "comme",
    "afin",
    "lors",
    "dont",
    "etc",
    "c",
    "d",
    "j",
    "l",
    "m",
    "n",
    "s",
    "t",
    "y",
]

# Mots-outils propres au corpus : formules de politesse, abréviations,
# darija/arabizi fréquents et placeholders. Ils n'aident pas la classification.
DOMAIN_STOP_WORDS = [
    "bonjour",
    "bonsoir",
    "salut",
    "madame",
    "monsieur",
    "salam",
    "bsr",
    "slt",
    "svp",
    "stp",
    "merci",
    "cordialement",
    "3afak",
    "nom",
    "matricule",
]

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
FIGURE_PATH = FIG_DIR / "confusion_matrix_baseline.png"
REPORT_PATH = REPORT_DIR / "classification_report_baseline.txt"
METRICS_PATH = REPORT_DIR / "metriques_baseline.json"


# ---------------------------------------------------------------------------
# Données et pipeline
# ---------------------------------------------------------------------------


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


def build_stop_words() -> list[str]:
    """Liste d'arrêt française maison enrichie du vocabulaire métier."""
    return sorted(set(FRENCH_STOP_WORDS) | set(DOMAIN_STOP_WORDS))


def build_pipeline(classifier, stop_words: list[str]) -> Pipeline:
    """TF-IDF (uni- et bigrammes) suivi d'un classifieur linéaire."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    stop_words=stop_words,
                ),
            ),
            ("clf", classifier),
        ]
    )


def candidate_models(stop_words: list[str]) -> dict[str, Pipeline]:
    """Les deux classifieurs comparés, avec leurs graines fixées."""
    return {
        "LogisticRegression": build_pipeline(
            LogisticRegression(max_iter=2000, random_state=SEED), stop_words
        ),
        "LinearSVC": build_pipeline(LinearSVC(random_state=SEED), stop_words),
    }


def tune_model(pipeline: Pipeline, X_train: pd.Series, y_train: pd.Series) -> GridSearchCV:
    """Recherche de C par validation croisée stratifiée, score F1-macro."""
    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"clf__C": C_VALUES},
        scoring="f1_macro",
        cv=cross_validation,
        n_jobs=1,  # corpus réduit : le parallélisme apporte plus de bruit que de gain
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------


def evaluate(model: Pipeline, X: pd.Series, y: pd.Series) -> dict:
    """Métriques principales + rapport de classification détaillé."""
    predictions = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision_macro": float(
            precision_score(y, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(recall_score(y, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, predictions, average="weighted", zero_division=0)),
        "report": classification_report(
            y,
            predictions,
            labels=CATEGORIES,
            target_names=CATEGORIES,
            digits=3,
            zero_division=0,
        ),
    }


def plot_confusion_matrix(
    model: Pipeline, X_test: pd.Series, y_test: pd.Series, model_name: str
) -> Path:
    """Matrice de confusion normalisée par classe réelle, exportée en 300 dpi."""
    predictions = model.predict(X_test)
    matrix = confusion_matrix(y_test, predictions, labels=CATEGORIES, normalize="true")
    accuracy = accuracy_score(y_test, predictions)

    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Proportion de la classe réelle"},
        xticklabels=CATEGORIES,
        yticklabels=CATEGORIES,
        ax=ax,
    )
    ax.set_title(
        f"Matrice de confusion normalisée - {model_name}\n(accuracy test = {accuracy:.3f})"
    )
    ax.set_xlabel("Catégorie prédite")
    ax.set_ylabel("Catégorie réelle")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return FIGURE_PATH


def build_report(
    best_name: str,
    best_params: dict[str, float],
    cv_score: float,
    validation: dict,
    test_metrics: dict[str, dict],
) -> str:
    """Rapport texte lisible, sauvegardé dans reports/."""
    lines = [
        "=" * 62,
        "Baseline TF-IDF + modèles linéaires - routage des demandes EMSI",
        "=" * 62,
        f"Meilleur modèle (choisi sur validation) : {best_name}",
        f"Hyperparamètre retenu : C = {best_params['clf__C']}",
        f"Score de validation croisée (F1-macro, 5 plis) : {cv_score:.3f}",
        "",
        f"Accuracy validation : {validation['accuracy']:.3f}",
        f"F1-macro validation : {validation['f1_macro']:.3f}",
        "",
        "--- Rapport de classification : validation ---",
        validation["report"],
        "--- Rapport de classification : test ---",
    ]
    for name, metrics in test_metrics.items():
        lines.extend(
            [
                f"[{name}]",
                f"Accuracy        : {metrics['accuracy']:.3f}",
                f"Precision macro : {metrics['precision_macro']:.3f}",
                f"Recall macro    : {metrics['recall_macro']:.3f}",
                f"F1-macro        : {metrics['f1_macro']:.3f}",
                "",
                metrics["report"],
            ]
        )
    return "\n".join(lines)


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    splits = load_splits()
    X_train = splits["train"][TEXT_COLUMN].astype(str)
    y_train = splits["train"][TARGET_COLUMN]
    X_val = splits["val"][TEXT_COLUMN].astype(str)
    y_val = splits["val"][TARGET_COLUMN]
    X_test = splits["test"][TEXT_COLUMN].astype(str)
    y_test = splits["test"][TARGET_COLUMN]

    stop_words = build_stop_words()
    print(f"Corpus : train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    print(f"Mots-outils : {len(stop_words)} entrées (français + vocabulaire métier)\n")

    searches: dict[str, GridSearchCV] = {}
    results: dict[str, dict] = {}

    for name, pipeline in candidate_models(stop_words).items():
        search = tune_model(pipeline, X_train, y_train)
        validation = evaluate(search.best_estimator_, X_val, y_val)
        searches[name] = search
        results[name] = {
            "best_params": {key: float(value) for key, value in search.best_params_.items()},
            "cv_f1_macro": float(search.best_score_),
            "validation": validation,
        }
        print(f"=== {name} ===")
        print(f"C retenu        : {search.best_params_['clf__C']}")
        print(f"F1-macro CV     : {search.best_score_:.3f}")
        print(f"F1-macro val    : {validation['f1_macro']:.3f}")
        print(f"Accuracy val    : {validation['accuracy']:.3f}\n")

    # Sélection sur la validation, jamais sur le test.
    best_name = max(results, key=lambda model_name: results[model_name]["validation"]["f1_macro"])
    best_search = searches[best_name]
    best_params = results[best_name]["best_params"]
    print(f">>> Meilleur modèle sur validation : {best_name} (C={best_params['clf__C']})\n")

    test_metrics = {
        name: evaluate(search.best_estimator_, X_test, y_test) for name, search in searches.items()
    }

    print("=== Évaluation sur le jeu de test ===")
    for name, metrics in test_metrics.items():
        marker = " (retenu)" if name == best_name else ""
        print(
            f"{name}{marker} : accuracy={metrics['accuracy']:.3f} "
            f"precision={metrics['precision_macro']:.3f} "
            f"recall={metrics['recall_macro']:.3f} "
            f"f1-macro={metrics['f1_macro']:.3f}"
        )
    print()
    print(f"--- Rapport de classification : {best_name} (test) ---")
    print(test_metrics[best_name]["report"])

    figure_path = plot_confusion_matrix(
        best_search.best_estimator_, X_test, y_test, best_name
    )
    print(f"Matrice de confusion : {figure_path.relative_to(ROOT)}")

    report = build_report(
        best_name=best_name,
        best_params=best_params,
        cv_score=results[best_name]["cv_f1_macro"],
        validation=results[best_name]["validation"],
        test_metrics=test_metrics,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")

    metrics_payload = {
        "seed": SEED,
        "tfidf": {"max_features": 5000, "ngram_range": [1, 2], "stop_words": len(stop_words)},
        "c_values": C_VALUES,
        "best_model": best_name,
        "best_params": best_params,
        "models": {
            name: {
                "best_params": data["best_params"],
                "cv_f1_macro": data["cv_f1_macro"],
                "validation": {k: v for k, v in data["validation"].items() if k != "report"},
                "test": {k: v for k, v in test_metrics[name].items() if k != "report"},
            }
            for name, data in results.items()
        },
    }
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Rapport texte        : {REPORT_PATH.relative_to(ROOT)}")
    print(f"Métriques JSON       : {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
