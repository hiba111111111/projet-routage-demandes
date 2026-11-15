"""Comparaison des trois approches sur le même jeu de test.

Le projet compare une baseline TF-IDF + LinearSVC, un CamemBERT fine-tuné et
un LLM en prompting. Aucune prédiction par message n'était conservée : ce
script les reconstruit toutes sur `data/processed/test.csv`, avec le même
découpage et la même graine, puis mesure les temps et les coûts.

Le LLM est évalué avec le backend `simulation` de `src/evaluate_llm.py`
(aucune clé d'API disponible ici) : les colonnes LLM décrivent un répondeur à
règles, pas un modèle de langage réel. Le drapeau `est_simulation` est écrit
dans le JSON pour que la comparaison ne puisse pas être lue de travers.

Sorties :
    reports/predictions_test.csv       prédictions par message et par approche
    reports/comparaison_approches.json métriques, matrices, temps, coûts, erreurs

Usage :
    python src/comparer_approches.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_models import (  # noqa: E402
    CATEGORIES,
    build_pipeline,
    build_stop_words,
)
from evaluate_llm import (  # noqa: E402
    PRIX_KWH_USD,
    PUISSANCE_W,
    SimulatedLLM,
    classifier_message,
    estimer_couts,
)

SEED = 42
TEXT_COLUMN = "texte"
TARGET_COLUMN = "categorie"

DOSSIER_DONNEES = RACINE / "data" / "processed"
DOSSIER_RAPPORTS = RACINE / "reports"
DOSSIER_MODELES = RACINE / "models"
MODELE_CAMEMBERT = DOSSIER_MODELES / "camembert"

FICHIER_PREDICTIONS = DOSSIER_RAPPORTS / "predictions_test.csv"
FICHIER_COMPARAISON = DOSSIER_RAPPORTS / "comparaison_approches.json"
FICHIER_CAMEMBERT = DOSSIER_RAPPORTS / "metriques_camembert.json"

MAX_LENGTH = 128
BATCH_SIZE = 16

# Coût marginal d'une inférence locale : électricité du CPU, matériel amorti.
def cout_local_pour_1000(duree_moyenne_s: float) -> float:
    """Électricité consommée par 1 000 messages, en USD."""
    secondes = duree_moyenne_s * 1000
    kwh = PUISSANCE_W * secondes / 3600 / 1000
    return round(kwh * PRIX_KWH_USD, 6)


def charger_test() -> pd.DataFrame:
    """Jeu de test unique, partagé par les trois approches."""
    chemin = DOSSIER_DONNEES / "test.csv"
    if not chemin.exists():
        raise FileNotFoundError(
            f"{chemin} introuvable : lancer d'abord `python src/generate_dataset.py`."
        )
    return pd.read_csv(chemin)


def metriques(y_reel: list[str], y_predit: list[str]) -> dict:
    """Métriques comparables entre approches (mêmes classes, même ordre)."""
    return {
        "accuracy": float(accuracy_score(y_reel, y_predit)),
        "precision_macro": float(
            precision_score(y_reel, y_predit, labels=CATEGORIES, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_reel, y_predit, labels=CATEGORIES, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_reel, y_predit, labels=CATEGORIES, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_reel, y_predit, labels=CATEGORIES, average="weighted", zero_division=0)
        ),
        "f1_par_classe": {
            categorie: round(
                f1_score(
                    y_reel,
                    y_predit,
                    labels=[categorie],
                    average="macro",
                    zero_division=0,
                ),
                3,
            )
            for categorie in CATEGORIES
        },
    }


def predire_baseline(textes_train: list[str], y_train: list[str], textes_test: list[str]) -> dict:
    """Réentraîne la configuration retenue en partie 3 (LinearSVC, C = 10)."""
    pipeline = build_pipeline(LinearSVC(C=10.0, random_state=SEED), build_stop_words())
    debut = time.perf_counter()
    pipeline.fit(textes_train, y_train)
    duree_train = time.perf_counter() - debut

    debut = time.perf_counter()
    predictions = pipeline.predict(textes_test).tolist()
    duree_inference = (time.perf_counter() - debut) / len(textes_test)
    return {
        "predictions": predictions,
        "temps_entrainement_s": round(duree_train, 2),
        "temps_inference_s": round(duree_inference, 6),
    }


def predire_camembert(textes_test: list[str]) -> dict:
    """Charge le modèle fine-tuné sauvegardé et prédit par lots sur CPU/GPU."""
    if not (MODELE_CAMEMBERT / "model.safetensors").exists():
        raise FileNotFoundError(
            f"{MODELE_CAMEMBERT} introuvable : lancer d'abord `python src/train_camembert.py`."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(MODELE_CAMEMBERT)
    # `tokenizer.json` ne porte pas le pad_token déclaré par la classe lente.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<pad>"
    modele = AutoModelForSequenceClassification.from_pretrained(MODELE_CAMEMBERT).to(device)
    modele.config.pad_token_id = tokenizer.pad_token_id
    modele.eval()

    # `save_pretrained` conserve les étiquettes génériques LABEL_0..4 : on se
    # fie à l'ordre des classes utilisé pendant l'entraînement.
    etiquettes = [modele.config.id2label[index] for index in range(len(CATEGORIES))]
    if set(etiquettes) != set(CATEGORIES):
        etiquettes = list(CATEGORIES)

    predictions: list[str] = []
    debut = time.perf_counter()
    with torch.inference_mode():
        for depart in range(0, len(textes_test), BATCH_SIZE):
            lot = textes_test[depart : depart + BATCH_SIZE]
            encoded = tokenizer(
                lot,
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
                return_tensors="pt",
            )
            encoded = {cle: valeur.to(device) for cle, valeur in encoded.items()}
            logits = modele(**encoded).logits
            predictions.extend(
                etiquettes[index] for index in logits.argmax(dim=-1).cpu().tolist()
            )
    duree_inference = (time.perf_counter() - debut) / len(textes_test)

    temps_entrainement = None
    if FICHIER_CAMEMBERT.exists():
        temps_entrainement = json.loads(FICHIER_CAMEMBERT.read_text(encoding="utf-8")).get(
            "training_seconds"
        )
    return {
        "predictions": predictions,
        "temps_entrainement_s": temps_entrainement,
        "temps_inference_s": round(duree_inference, 6),
        "parametres": f"{sum(p.numel() for p in modele.parameters()) / 1e6:.0f} M paramètres",
    }


def predire_llm(textes_test: list[str]) -> dict:
    """Prompting zero-shot via le backend simulation de evaluate_llm."""
    repondeur = SimulatedLLM()
    lignes = [
        classifier_message(repondeur, texte, few_shot=False, cle=index)
        for index, texte in enumerate(textes_test)
    ]
    predictions = [
        ligne["categorie"] if ligne["categorie"] is not None else "non_classe"
        for ligne in lignes
    ]
    tokens_entree = statistics.fmean(ligne["tokens_entree"] for ligne in lignes)
    tokens_sortie = statistics.fmean(ligne["tokens_sortie"] for ligne in lignes)
    return {
        "predictions": predictions,
        "confiances": [ligne["confiance"] for ligne in lignes],
        "tentatives": [ligne["tentatives"] for ligne in lignes],
        "temps_inference_s": round(
            statistics.fmean(ligne["duree_s"] for ligne in lignes), 6
        ),
        "temps_entrainement_s": 0.0,
        "tokens_entree_moyen": round(tokens_entree, 2),
        "tokens_sortie_moyen": round(tokens_sortie, 2),
        "details": repondeur.details,
    }


def paires_de_confusion(y_reel: list[str], y_predit: list[str]) -> list[dict]:
    """Couples (réel, prédit) fautifs, du plus fréquent au moins fréquent."""
    compteur: dict[tuple[str, str], int] = {}
    for reel, predit in zip(y_reel, y_predit):
        if reel != predit:
            compteur[(reel, predit)] = compteur.get((reel, predit), 0) + 1
    return [
        {"reel": reel, "predit": predit, "n": nombre}
        for (reel, predit), nombre in sorted(compteur.items(), key=lambda item: -item[1])
    ]


def main() -> None:
    DOSSIER_RAPPORTS.mkdir(exist_ok=True)
    test = charger_test()
    textes_test = test[TEXT_COLUMN].astype(str).tolist()
    y_reel = test[TARGET_COLUMN].tolist()
    train = pd.read_csv(DOSSIER_DONNEES / "train.csv")
    print(f"Jeu de test : {len(test)} messages | entraînement : {len(train)} messages")

    print("\n[1/3] Baseline TF-IDF + LinearSVC ...")
    baseline = predire_baseline(
        train[TEXT_COLUMN].astype(str).tolist(), train[TARGET_COLUMN].tolist(), textes_test
    )

    print("[2/3] CamemBERT fine-tuné (CPU) ...")
    camembert = predire_camembert(textes_test)

    print("[3/3] LLM en prompting (backend simulation) ...")
    llm = predire_llm(textes_test)

    predictions = pd.DataFrame(
        {
            "id": test["id"],
            "texte": test[TEXT_COLUMN],
            "categorie_reelle": y_reel,
            "urgence_reelle": test["urgence"],
            "sentiment_reel": test["sentiment"],
            "baseline": baseline["predictions"],
            "camembert": camembert["predictions"],
            "llm": llm["predictions"],
            "confiance_llm": llm["confiances"],
            "tentatives_llm": llm["tentatives"],
        }
    )
    predictions.to_csv(FICHIER_PREDICTIONS, index=False, encoding="utf-8")

    resultats: dict[str, dict] = {}
    approches = {
        "baseline": (
            "Baseline TF-IDF + LinearSVC",
            baseline,
            "Faible : 5 000 traits TF-IDF et un SVM linéaire, entraînement en moins d'une seconde",
        ),
        "camembert": (
            "CamemBERT fine-tuné",
            camembert,
            "Élevée : 110 M paramètres, 8 époques et 20 minutes de CPU pour l'entraînement",
        ),
        "llm": (
            "LLM en prompting (zero-shot)",
            llm,
            "Nulle côté entraînement, mais dépendance à un service externe et prompt à maintenir",
        ),
    }
    for cle, (nom, brut, complexite) in approches.items():
        metriques_approche = metriques(y_reel, brut["predictions"])
        if cle == "llm":
            cout_1000 = estimer_couts(llm["tokens_entree_moyen"], llm["tokens_sortie_moyen"])
            cout_usd = cout_1000["gpt-4o-mini"]["total_usd"]
        else:
            cout_1000 = {"local": cout_local_pour_1000(brut["temps_inference_s"])}
            cout_usd = cout_1000["local"]
        erreurs = sum(1 for reel, predit in zip(y_reel, brut["predictions"]) if reel != predit)
        resultats[cle] = {
            "nom": nom,
            "complexite": complexite,
            "n_erreurs": erreurs,
            **metriques_approche,
            "temps_entrainement_s": brut["temps_entrainement_s"],
            "temps_inference_s": brut["temps_inference_s"],
            "cout_1000_messages_usd": cout_usd,
            "couts_detail": cout_1000,
            "matrice_confusion": confusion_matrix(
                y_reel, brut["predictions"], labels=CATEGORIES
            ).tolist(),
            "paires_confusion": paires_de_confusion(y_reel, brut["predictions"]),
        }
        print(
            f"    {nom:32s} accuracy={metriques_approche['accuracy']:.3f} "
            f"F1-macro={metriques_approche['f1_macro']:.3f} "
            f"({erreurs} erreurs, {brut['temps_inference_s'] * 1000:.2f} ms/message)"
        )

    erreurs_detail = predictions[
        (predictions["baseline"] != predictions["categorie_reelle"])
        | (predictions["camembert"] != predictions["categorie_reelle"])
        | (predictions["llm"] != predictions["categorie_reelle"])
    ]
    comparaison = {
        "seed": SEED,
        "jeu": {
            "fichier": "data/processed/test.csv",
            "n_messages": int(len(test)),
            "n_entrainement": int(len(train)),
        },
        "backend_llm": {
            "est_simulation": True,
            "avertissement": llm["details"]["avertissement"],
        },
        "approches": resultats,
        "messages_erroneux": int(len(erreurs_detail)),
        "accord_des_trois": int(
            (
                (predictions["baseline"] == predictions["camembert"])
                & (predictions["camembert"] == predictions["llm"])
            ).sum()
        ),
        "accords_deux_a_deux": {
            "baseline_camembert": int(
                (predictions["baseline"] == predictions["camembert"]).sum()
            ),
            "baseline_llm": int((predictions["baseline"] == predictions["llm"]).sum()),
            "camembert_llm": int((predictions["camembert"] == predictions["llm"]).sum()),
        },
        "erreurs": erreurs_detail.drop(columns=["texte"]).to_dict(orient="records"),
    }
    FICHIER_COMPARAISON.write_text(
        json.dumps(comparaison, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nPrédictions : {FICHIER_PREDICTIONS}")
    print(f"Synthèse    : {FICHIER_COMPARAISON}")
    print(
        f"\nMessages erronés par au moins une approche : {len(erreurs_detail)}/{len(test)}"
        f" | accord des trois : {comparaison['accord_des_trois']}/{len(test)}"
    )


if __name__ == "__main__":
    main()
