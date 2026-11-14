"""Évaluation de l'approche LLM en prompting pour le routage des demandes EMSI.

Deux prompts sont comparés sur le jeu de test :

- **zero-shot** : rôle, description des 5 catégories, des 3 niveaux d'urgence et
  des 3 sentiments, consigne de sortie JSON strict ;
- **few-shot** : mêmes consignes, précédées de 15 exemples annotés (3 par
  catégorie, français et darija/arabizi, urgences et tons variés).

Chaque réponse passe par un parsing robuste (extraction du premier objet JSON,
tolérance aux balises Markdown et au texte parasite), une normalisation des
libellés puis une validation **Pydantic** stricte (valeurs limitées aux listes
autorisées). Une réponse invalide déclenche une relance avec un rappel de
format ; le taux de validation et le nombre de relances sont mesurés.

Métriques produites : accuracy, precision / rappel / F1 macro pour la
catégorie, l'urgence et le sentiment, temps moyen par message et coût estimé
pour 1 000 messages.

Deux répondeurs sont disponibles :

- ``simulation`` (par défaut, aucune clé requise) : répondeur local à base de
  règles lexicales, déterministe, qui imite le contrat JSON d'un LLM et injecte
  volontairement des imperfections (texte parasite, balises Markdown, valeurs
  hors listes, JSON tronqué) pour exercer le parsing et la validation. Les
  métriques mesurent donc **ce simulateur, pas un vrai LLM** ;
- ``api`` : appel réel à une API compatible OpenAI (``/chat/completions``),
  activé dès qu'une clé est fournie (``LLM_API_KEY`` ou ``OPENAI_API_KEY``).

Sortie :
    reports/metriques_llm.json

Usage :
    python src/evaluate_llm.py                     # simulation, zero-shot + few-shot
    python src/evaluate_llm.py --afficher-prompts  # prompts rendus, sans évaluation
    python src/evaluate_llm.py --backend api --model gpt-4o-mini --limit 20
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------

SEED = 42
TEXT_COLUMN = "texte"

CATEGORIES = ["administratif", "pedagogique", "technique", "financier", "autre"]
URGENCES = ["faible", "moyenne", "elevee"]
SENTIMENTS = ["positif", "neutre", "negatif"]

MAX_TENTATIVES = 2  # premier essai + une relance avec rappel de format

# Latence simulée d'un aller-retour API, pour que le temps mesuré reste
# interprétable hors ligne. La valeur réelle mesurée est celle du système.
LATENCE_SIMULEE_S = 0.25

# Tarifs de référence (USD par million de tokens), ordres de grandeur publics
# utilisés uniquement pour dimensionner un budget, pas pour facturer.
TARIFS_REFERENCE: dict[str, dict[str, Any]] = {
    "gpt-4o-mini": {
        "entree": 0.15,
        "sortie": 0.60,
        "note": "API OpenAI, tarif public indicatif (USD / million de tokens)",
    },
    "mistral-small": {
        "entree": 0.20,
        "sortie": 0.60,
        "note": "API Mistral, tarif public indicatif (USD / million de tokens)",
    },
    "gpt-4o": {
        "entree": 2.50,
        "sortie": 10.00,
        "note": "API OpenAI, tarif public indicatif (USD / million de tokens)",
    },
}

# Hypothèses pour le coût marginal d'un modèle exécuté localement.
DUREE_INFERENCE_LOCALE_S = 0.12  # petit modèle sur CPU, par message
PUISSANCE_W = 65.0
PRIX_KWH_USD = 0.15

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
METRICS_PATH = REPORT_DIR / "metriques_llm.json"
BASELINE_METRICS_PATH = REPORT_DIR / "metriques_baseline.json"
CAMEMBERT_METRICS_PATH = REPORT_DIR / "metriques_camembert.json"

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Tu es un agent de routage des demandes étudiantes de l'EMSI (École marocaine des sciences de l'ingénieur).

Ta tâche : analyser un message d'étudiant (français, darija ou arabizi) et le classer sur trois axes, puis renvoyer UNIQUEMENT un objet JSON.

Catégories (clé "categorie") :
- "administratif" : scolarité et documents — attestations, relevés de notes, certificats, carte étudiante, inscription, convention de stage ou de PFE, soutenance, duplicata.
- "pedagogique" : enseignement — cours, emploi du temps, groupes de TD/TP, notes et examens, rattrapages, absences, difficultés pédagogiques, tutorat.
- "technique" : informatique — mot de passe, connexion, wifi, VPN, plateforme ou portail, salle informatique, matériel (projecteur, imprimante), bug.
- "financier" : frais de scolarité, paiements, échéanciers, pénalités, bourses, reçus et soldes.
- "autre" : tout le reste — demandes multi-services, rendez-vous, événements, remerciements, messages trop vagues pour trancher.

Niveaux d'urgence (clé "urgence") :
- "faible" : pas de blocage, simple information, échéance lointaine.
- "moyenne" : gêne réelle mais l'étudiant peut attendre quelques jours.
- "elevee" : blocage immédiat ou échéance du jour ou du lendemain (examen, paiement, accès).

Sentiment (clé "sentiment") :
- "positif" : remerciements, ton satisfait ou coopératif.
- "neutre" : demande factuelle, sans émotion marquée.
- "negatif" : agacement, reproche, déception, insistance mécontente.

Règles de sortie :
1. Réponds uniquement avec un objet JSON valide, sans texte avant ou après, sans balise Markdown.
2. Quatre clés exactement : "categorie", "urgence", "sentiment", "confiance".
3. Les valeurs de "categorie", "urgence" et "sentiment" doivent être prises dans les listes ci-dessus, en minuscules et sans accent.
4. "confiance" est un nombre décimal entre 0 et 1 (par exemple 0.82) qui traduit ton degré de certitude.
5. Si le message est ambigu, choisis la catégorie la plus probable et baisse "confiance" ; n'utilise "autre" que si aucun service ne domine clairement.

Format attendu :
{"categorie": "...", "urgence": "...", "sentiment": "...", "confiance": 0.0}"""

# Exemples few-shot : messages du jeu d'entraînement (jamais du test), choisis
# pour couvrir les 5 catégories, le français et le darija/arabizi, les trois
# niveaux d'urgence et les trois tons.
EXEMPLES_FEW_SHOT: list[dict[str, Any]] = [
    {
        "texte": "madame, monsieur, je souhaiterais obtennir une attestation de scolarité pour mon dossier de visa.",
        "sortie": {
            "categorie": "administratif",
            "urgence": "faible",
            "sentiment": "neutre",
            "confiance": 0.93,
        },
    },
    {
        "texte": "salam, convention de stage dyali f entreprise, wach khessni nji l'ecole? 3afak bzerba hadchi ma mzyan, 3afak",
        "sortie": {
            "categorie": "administratif",
            "urgence": "elevee",
            "sentiment": "negatif",
            "confiance": 0.88,
        },
    },
    {
        "texte": "bonsoir, carte etudiante perdue, duplicata? franchement, ce n'est pas normal de laisser les étudiants sans réponse.",
        "sortie": {
            "categorie": "administratif",
            "urgence": "moyenne",
            "sentiment": "negatif",
            "confiance": 0.90,
        },
    },
    {
        "texte": "bsr serait-il possible de changer de groupe de td pour gestion de projet?",
        "sortie": {
            "categorie": "pedagogique",
            "urgence": "moyenne",
            "sentiment": "neutre",
            "confiance": 0.91,
        },
    },
    {
        "texte": "3afak, cours dyal anglais ma kaynach had l simana",
        "sortie": {
            "categorie": "pedagogique",
            "urgence": "moyenne",
            "sentiment": "neutre",
            "confiance": 0.84,
        },
    },
    {
        "texte": "pourrais-je avoir le polycopié du cours de java? je ne peux plus avancer sans votre retour aujourd'hui.",
        "sortie": {
            "categorie": "pedagogique",
            "urgence": "elevee",
            "sentiment": "neutre",
            "confiance": 0.87,
        },
    },
    {
        "texte": "bsr, je n'arrive pas à me connecter au réseau wifi de l'école avec mon téléphone.",
        "sortie": {
            "categorie": "technique",
            "urgence": "moyenne",
            "sentiment": "neutre",
            "confiance": 0.94,
        },
    },
    {
        "texte": "j'ai oublié mon mot de pase et je ne peux plus consulter mes notes. 3afak choufou m3ana",
        "sortie": {
            "categorie": "technique",
            "urgence": "elevee",
            "sentiment": "neutre",
            "confiance": 0.92,
        },
    },
    {
        "texte": "bsr, vpn kayt9te3 bzaf chhal men merra w ana kansowel",
        "sortie": {
            "categorie": "technique",
            "urgence": "moyenne",
            "sentiment": "negatif",
            "confiance": 0.85,
        },
    },
    {
        "texte": "salam, bghit echeancier dyal frais, 3afak 3afak bzerba 3afak jawbouni",
        "sortie": {
            "categorie": "financier",
            "urgence": "elevee",
            "sentiment": "neutre",
            "confiance": 0.90,
        },
    },
    {
        "texte": "bonjour, la pénalité appliquée sur mon compte ne correspond pas au montant annoncé. 3afak",
        "sortie": {
            "categorie": "financier",
            "urgence": "moyenne",
            "sentiment": "neutre",
            "confiance": 0.89,
        },
    },
    {
        "texte": "slt combien je dois encore? merci beaucoup pour votre aide. bghit jawab daba",
        "sortie": {
            "categorie": "financier",
            "urgence": "faible",
            "sentiment": "positif",
            "confiance": 0.82,
        },
    },
    {
        "texte": "Salut, mon message concerne à la fois mes notes et mon paiement, je ne sais pas qui contacter.",
        "sortie": {
            "categorie": "autre",
            "urgence": "moyenne",
            "sentiment": "neutre",
            "confiance": 0.86,
        },
    },
    {
        "texte": "bonsoir, je tenais simpelment à remercier l'équipe pour son accueil cette semaine.",
        "sortie": {
            "categorie": "autre",
            "urgence": "faible",
            "sentiment": "positif",
            "confiance": 0.95,
        },
    },
    {
        "texte": "j'ai un problème, pouvez-vous m'aider? c'est urgent, merci de me répondre aujourd'hui. je suis vraimnt déçu par le manque de suivi.",
        "sortie": {
            "categorie": "autre",
            "urgence": "elevee",
            "sentiment": "negatif",
            "confiance": 0.80,
        },
    },
]

RAPPEL_JSON = (
    "\n\nRappel : ta réponse précédente n'était pas exploitable. "
    "Réponds uniquement avec l'objet JSON demandé "
    '(clés "categorie", "urgence", "sentiment", "confiance"), '
    "sans texte, sans commentaire et sans balise Markdown."
)


def formater_exemple(exemple: dict[str, Any]) -> str:
    """Rend la sortie attendue d'un exemple en JSON compact."""
    return json.dumps(exemple["sortie"], ensure_ascii=False)


def construire_prompt_utilisateur(message: str, few_shot: bool) -> str:
    """Prompt utilisateur : le message seul (zero-shot) ou précédé des exemples."""
    if not few_shot:
        return f'Message de l\'étudiant :\n"""\n{message}\n"""\n\nRéponse JSON :'

    blocs = [
        "Voici des exemples de messages déjà traités, pour calibrer la catégorie, "
        "le niveau d'urgence et le ton :",
        "",
    ]
    for exemple in EXEMPLES_FEW_SHOT:
        blocs.extend(
            [
                f'Message : """{exemple["texte"]}"""',
                f"Réponse : {formater_exemple(exemple)}",
                "",
            ]
        )
    blocs.extend(
        [
            "À ton tour, avec le même format de réponse.",
            "",
            f'Message : """{message}"""',
            "",
            "Réponse :",
        ]
    )
    return "\n".join(blocs)


# ---------------------------------------------------------------------------
# Schéma Pydantic et parsing robuste
# ---------------------------------------------------------------------------

class PredictionLLM(BaseModel):
    """Schéma strict de la sortie attendue : aucune clé ni valeur hors contrat."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    categorie: Literal["administratif", "pedagogique", "technique", "financier", "autre"]
    urgence: Literal["faible", "moyenne", "elevee"]
    sentiment: Literal["positif", "neutre", "negatif"]
    confiance: float = Field(ge=0.0, le=1.0)

    @field_validator("categorie", "urgence", "sentiment", mode="before")
    @classmethod
    def normaliser_libelle(cls, valeur: Any, info) -> str:
        """Tolère casse, accents, tirets et quelques synonymes, puis reste strict."""
        if not isinstance(valeur, str):
            raise ValueError(
                f"valeur non textuelle pour {info.field_name!r} : {valeur!r}"
            )
        cle = sans_accent(valeur).strip().lower().replace("-", "_")
        alias = ALIASES[info.field_name]
        if cle in alias:
            return alias[cle]
        autorisees = ALLOWED[info.field_name]
        raise ValueError(
            f"{valeur!r} n'appartient pas aux valeurs autorisées {autorisees}"
        )

    @field_validator("confiance", mode="before")
    @classmethod
    def normaliser_confiance(cls, valeur: Any) -> float:
        """Accepte 0.82, "0.82", "82 %" ou 82 (interprété comme un pourcentage)."""
        if isinstance(valeur, str):
            valeur = valeur.strip().rstrip("%").replace(",", ".")
        try:
            nombre = float(valeur)
        except (TypeError, ValueError):
            raise ValueError(f"confiance non numérique : {valeur!r}") from None
        if 1.0 < nombre <= 100.0:
            nombre /= 100.0
        return nombre


ALLOWED: dict[str, list[str]] = {
    "categorie": CATEGORIES,
    "urgence": URGENCES,
    "sentiment": SENTIMENTS,
}

# Synonymes acceptés : ils évitent de perdre un message pour une variante de
# vocabulaire, sans jamais élargir l'ensemble des valeurs possibles.
ALIASES: dict[str, dict[str, str]] = {
    "categorie": {
        "administratif": "administratif",
        "administrative": "administratif",
        "scolarite": "administratif",
        "pedagogique": "pedagogique",
        "pedagogie": "pedagogique",
        "technique": "technique",
        "informatique": "technique",
        "financier": "financier",
        "finance": "financier",
        "autre": "autre",
        "other": "autre",
    },
    "urgence": {
        "faible": "faible",
        "basse": "faible",
        "moyenne": "moyenne",
        "medium": "moyenne",
        "moderee": "moyenne",
        "elevee": "elevee",
        "haute": "elevee",
        "high": "elevee",
    },
    "sentiment": {
        "positif": "positif",
        "positive": "positif",
        "neutre": "neutre",
        "neutral": "neutre",
        "negatif": "negatif",
        "negative": "negatif",
    },
}


class ReponseInvalide(Exception):
    """Réponse non exploitable : JSON absent, tronqué, ou hors schéma."""


def sans_accent(texte: str) -> str:
    """Supprime les diacritiques (é → e) sans toucher au reste du texte."""
    decompose = unicodedata.normalize("NFD", texte)
    return "".join(c for c in decompose if unicodedata.category(c) != "Mn")


def blocs_accolades(texte: str) -> list[str]:
    """Extrait les objets JSON équilibrés, en ignorant les accolades des chaînes."""
    blocs: list[str] = []
    debut: int | None = None
    profondeur = 0
    dans_chaine = False
    echappe = False
    for position, caractere in enumerate(texte):
        if dans_chaine:
            if echappe:
                echappe = False
            elif caractere == "\\":
                echappe = True
            elif caractere == '"':
                dans_chaine = False
            continue
        if caractere == '"':
            dans_chaine = True
        elif caractere == "{":
            if profondeur == 0:
                debut = position
            profondeur += 1
        elif caractere == "}" and profondeur:
            profondeur -= 1
            if profondeur == 0 and debut is not None:
                blocs.append(texte[debut : position + 1])
                debut = None
    # L'objet le plus externe est trouvé en dernier : on l'essaie en premier.
    return blocs[::-1]


def extraire_json(brut: str) -> dict[str, Any]:
    """Récupère le premier objet JSON exploitable d'une réponse bavarde."""
    if not brut or not brut.strip():
        raise ReponseInvalide("réponse vide")
    texte = brut.strip()
    candidats = [
        bloc.strip()
        for bloc in re.findall(r"```(?:json)?\s*(.*?)```", texte, flags=re.DOTALL | re.IGNORECASE)
    ]
    candidats.append(texte)
    for candidat in candidats:
        for bloc in blocs_accolades(candidat):
            try:
                objet = json.loads(bloc)
            except json.JSONDecodeError:
                continue
            if isinstance(objet, dict):
                return objet
    raise ReponseInvalide("aucun objet JSON exploitable dans la réponse")


def valider_reponse(brut: str) -> PredictionLLM:
    """Parsing puis validation stricte ; lève ReponseInvalide en cas d'échec."""
    objet = extraire_json(brut)
    try:
        return PredictionLLM.model_validate(objet)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(partie) for partie in erreur['loc']) or 'objet'} : {erreur['msg']}"
            for erreur in exc.errors()
        )
        raise ReponseInvalide(f"schéma invalide ({details})") from exc


# ---------------------------------------------------------------------------
# Répondeurs (LLM simulé ou API réelle)
# ---------------------------------------------------------------------------

def estimer_tokens(texte: str) -> int:
    """Approximation usuelle : ~4 caractères par token pour du français."""
    return max(1, math.ceil(len(texte) / 4))


class Repondeur(Protocol):
    """Interface minimale d'un backend LLM."""

    details: dict[str, Any]

    def repondre(
        self, system: str, user: str, cle: int, message: str, tentative: int
    ) -> tuple[str, dict[str, int]]:
        """Retourne (texte brut, usage tokens entrée/sortie)."""


# Lexique du simulateur : motifs normalisés (sans accent, minuscules) avec un
# poids, pour approcher un classifieur lexical explicite.
LEXIQUE: list[tuple[str, str, float]] = [
    # financier
    ("frais de scolarite", "financier", 3),
    ("frais", "financier", 2),
    ("paiement", "financier", 3),
    ("payer", "financier", 2),
    ("penalite", "financier", 3),
    ("echeancier", "financier", 3),
    ("solde", "financier", 3),
    ("montant", "financier", 2),
    ("facture", "financier", 2),
    ("versement", "financier", 2),
    ("bourse", "financier", 2),
    ("buorse", "financier", 2),
    ("recu", "financier", 1),
    ("dinar", "financier", 1),
    # administratif
    ("attestation", "administratif", 3),
    ("releve de notes", "administratif", 3),
    ("releve", "administratif", 2),
    ("certificat", "administratif", 3),
    ("carte etudiante", "administratif", 3),
    ("carte", "administratif", 1),
    ("inscription", "administratif", 2),
    ("duplicata", "administratif", 3),
    ("convention", "administratif", 3),
    ("stage", "administratif", 2),
    ("pfe", "administratif", 2),
    ("soutenance", "administratif", 2),
    ("diplome", "administratif", 2),
    ("dossier", "administratif", 1),
    ("scolarite", "administratif", 1),
    # technique
    ("mot de passe", "technique", 3),
    ("mot de pase", "technique", 3),
    ("wifi", "technique", 3),
    ("vpn", "technique", 3),
    ("connexion", "technique", 2),
    ("connecter", "technique", 2),
    ("plateforme", "technique", 3),
    ("portail", "technique", 2),
    ("salle info", "technique", 3),
    ("projecteur", "technique", 3),
    ("imprimante", "technique", 3),
    ("ordinateur", "technique", 2),
    ("bug", "technique", 2),
    ("serveur", "technique", 2),
    ("acces", "technique", 1),
    # pedagogique
    ("emploi du temps", "pedagogique", 3),
    ("groupe de td", "pedagogique", 3),
    ("changer de groupe", "pedagogique", 3),
    ("cours", "pedagogique", 2),
    ("examen", "pedagogique", 3),
    ("rattrapage", "pedagogique", 3),
    ("note", "pedagogique", 1),
    ("absence", "pedagogique", 2),
    ("professeur", "pedagogique", 2),
    ("tutorat", "pedagogique", 2),
    ("polycopie", "pedagogique", 2),
    ("polyocpie", "pedagogique", 2),
    ("td", "pedagogique", 1),
    ("semestre", "pedagogique", 1),
]

MOTIFS_AUTRE: list[tuple[str, float]] = [
    ("plusieurs", 2),
    ("qui contacter", 3),
    ("plusieurs services", 3),
    ("remercier", 3),
    ("remerciement", 3),
    ("rendez-vous", 2),
    ("evenement", 2),
    ("club", 2),
    ("sport", 2),
    ("restaurant", 2),
    ("transport", 2),
    ("je ne sais pas", 2),
]

MOTIFS_URGENCE_ELEVEE = [
    "urgent",
    "urgence",
    "aujourd'hui",
    "aujourd hui",
    "demain",
    "avant demain",
    "dans l'heure",
    "au plus vite",
    "daba",
    "lyoum",
    "bzerba",
    "bloque",
    "bloquee",
    "deadline",
    "ne peux plus",
    "n'arrive plus",
]

MOTIFS_URGENCE_MOYENNE = [
    "svp",
    "slt",
    "3afak",
    "bghit",
    "possible",
    "rapidement",
    "vite",
    "depuis",
    "relance",
    "retard",
    "attente",
    "pas de reponse",
    "aucune reponse",
    "besoin",
]

MOTIFS_NEGATIF = [
    "ma mzyan",
    "pas normal",
    "inadmissible",
    "decu",
    "franchement",
    "refuse",
    "refus",
    "erreur",
    "ne fonctionne plus",
    "ma khdamch",
    "khdamch",
    "kayt9te3",
    "manque de suivi",
    "aucune reponse",
    "pas de reponse",
    "en retard",
    "n'existe pas",
    "ma kaynach",
    "perdu",
    "oublie",
    "pas encore",
    "probleme",
    "ne marche pas",
    "marche pas",
    "pas recu",
    "sans reponse",
    "deception",
    "ne peux plus",
]

MOTIFS_POSITIF = [
    "chokran",
    "remercier",
    "bravo",
    "satisfait",
    "excellent",
    "parfait",
    "bonne continuation",
]


def motif_present(texte_normalise: str, motif: str) -> bool:
    """Recherche un motif sur mot entier dans un texte déjà normalisé."""
    return re.search(rf"\b{re.escape(sans_accent(motif).lower())}\b", texte_normalise) is not None


def classer_message(message: str) -> dict[str, str | float]:
    """Classification lexicale déterministe servant de « LLM » simulé."""
    texte = sans_accent(message).lower()

    scores = {categorie: 0.0 for categorie in CATEGORIES}
    for motif, categorie, poids in LEXIQUE:
        if motif_present(texte, motif):
            scores[categorie] += poids
    for motif, poids in MOTIFS_AUTRE:
        if motif_present(texte, motif):
            scores["autre"] += poids

    classement = sorted(scores.items(), key=lambda element: element[1], reverse=True)
    meilleure, score = classement[0]
    _, second_score = classement[1]
    if score == 0:
        categorie, confiance = "autre", 0.45
    elif second_score >= 2 and score == second_score:
        # Deux services à égalité : le message ne désigne pas un service unique.
        categorie, confiance = "autre", 0.55
    else:
        categorie, confiance = meilleure, min(0.95, 0.55 + 0.1 * score)

    if any(motif_present(texte, motif) for motif in MOTIFS_URGENCE_ELEVEE):
        urgence = "elevee"
    elif any(motif_present(texte, motif) for motif in MOTIFS_URGENCE_MOYENNE):
        urgence = "moyenne"
    else:
        urgence = "faible"

    if any(motif_present(texte, motif) for motif in MOTIFS_NEGATIF):
        sentiment = "negatif"
    elif any(motif_present(texte, motif) for motif in MOTIFS_POSITIF):
        sentiment = "positif"
    else:
        sentiment = "neutre"

    return {
        "categorie": categorie,
        "urgence": urgence,
        "sentiment": sentiment,
        "confiance": round(confiance, 2),
    }


class SimulatedLLM:
    """Répondeur hors ligne déterministe imitant un LLM contraint par le prompt.

    Il produit le JSON demandé, et injecte volontairement des imperfections
    contrôlées (préambule bavard, balises Markdown, valeur d'urgence accentuée
    ou hors liste, JSON tronqué) afin d'exercer le parsing et la validation.
    Les métriques obtenues décrivent donc ce simulateur, pas un modèle réel.

    Le simulateur lit le message brut pour construire sa réponse : un vrai LLM
    ne verrait que le prompt. C'est une simplification assumée, sans effet sur
    le pipeline de parsing/validation évalué ici.
    """

    def __init__(self, latence_s: float = LATENCE_SIMULEE_S) -> None:
        self.latence_s = latence_s
        self.details = {
            "type": "simulation",
            "est_simulation": True,
            "description": (
                "répondeur local à base de règles lexicales, déterministe, "
                "avec imperfections de format injectées volontairement"
            ),
            "latence_simulee_s": latence_s,
            "avertissement": (
                "Aucune clé d'API n'était configurée : les métriques ci-dessous "
                "mesurent un SIMULATEUR de LLM, pas un modèle de langage réel. "
                "Pour des chiffres réels, relancer avec --backend api et une clé "
                "LLM_API_KEY."
            ),
        }

    def repondre(
        self, system: str, user: str, cle: int, message: str, tentative: int
    ) -> tuple[str, dict[str, int]]:
        generateur = random.Random(SEED * 100_003 + cle * 7 + tentative)
        # Latence d'aller-retour simulée (entier de 0,15 s à 0,45 s environ).
        time.sleep(max(0.0, self.latence_s + generateur.uniform(-0.10, 0.20)))

        objet = classer_message(message)
        tirage = generateur.random()

        if tentative == 1 and tirage < 0.04:
            # JSON tronqué : le parsing doit échouer proprement, puis relance.
            texte = json.dumps(objet, ensure_ascii=False)[: len(json.dumps(objet)) // 2]
        else:
            if tentative == 1 and tirage < 0.08:
                objet["urgence"] = "critique"  # hors liste : rejeté par Pydantic
            elif tentative == 1 and tirage < 0.13:
                objet["urgence"] = "élevée"  # accent : normalisé avant validation
            texte = json.dumps(objet, ensure_ascii=False)
            if tentative == 1 and tirage >= 0.87:
                texte = f"```json\n{texte}\n```"
            elif tentative == 1 and tirage >= 0.78:
                texte = f"Voici la classification retenue :\n{texte}"

        usage = {
            "tokens_entree": estimer_tokens(system) + estimer_tokens(user),
            "tokens_sortie": estimer_tokens(texte),
        }
        return texte, usage


class OpenAICompatibleLLM:
    """Client réel pour une API compatible OpenAI (chat completions)."""

    def __init__(self, modele: str, base_url: str, cle_api: str) -> None:
        self.modele = modele
        self.base_url = base_url.rstrip("/")
        self.cle_api = cle_api
        self.details = {
            "type": "api",
            "est_simulation": False,
            "description": "appel réel à une API compatible OpenAI (/chat/completions)",
            "modele": modele,
            "base_url": self.base_url,
        }

    def repondre(
        self, system: str, user: str, cle: int, message: str, tentative: int
    ) -> tuple[str, dict[str, int]]:
        charge = {
            "model": self.modele,
            "temperature": 0.0,
            "seed": SEED,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        requete = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(charge).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cle_api}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(requete, timeout=90) as reponse:
                donnees = json.loads(reponse.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {exc.code} : {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"API injoignable : {exc.reason}") from exc

        texte = donnees["choices"][0]["message"]["content"] or ""
        usage_api = donnees.get("usage") or {}
        return texte, {
            "tokens_entree": int(usage_api.get("prompt_tokens") or estimer_tokens(system + user)),
            "tokens_sortie": int(usage_api.get("completion_tokens") or estimer_tokens(texte)),
        }


def construire_repondeur(backend: str, modele: str | None, base_url: str | None) -> Repondeur:
    """Choisit le backend : API réelle si une clé existe, simulation sinon."""
    cle_api = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    backend_retenu = backend
    if backend == "auto":
        backend_retenu = "api" if cle_api else "simulation"

    if backend_retenu == "api":
        if not cle_api:
            raise SystemExit(
                "Backend 'api' demandé mais aucune clé trouvée : définir LLM_API_KEY "
                "(ou OPENAI_API_KEY), et éventuellement LLM_BASE_URL / LLM_MODEL."
            )
        return OpenAICompatibleLLM(
            modele=modele or os.environ.get("LLM_MODEL", "gpt-4o-mini"),
            base_url=base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
            cle_api=cle_api,
        )
    return SimulatedLLM()


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------

def charger_test(limite: int | None = None) -> pd.DataFrame:
    """Charge le jeu de test (ou un échantillon reproductible avec --limit)."""
    chemin = PROCESSED_DIR / "test.csv"
    if not chemin.exists():
        raise FileNotFoundError(
            f"{chemin} introuvable : lancer d'abord `python src/generate_dataset.py`."
        )
    frame = pd.read_csv(chemin)
    colonnes = {TEXT_COLUMN, "categorie", "urgence", "sentiment"}
    manquantes = colonnes - set(frame.columns)
    if manquantes:
        raise ValueError(f"Colonnes absentes de {chemin} : {sorted(manquantes)}")
    if limite is not None and limite < len(frame):
        # Échantillon stratifié et reproductible, pour les essais rapides.
        tirages = [
            groupe.sample(
                n=min(len(groupe), max(1, round(len(groupe) * limite / len(frame)))),
                random_state=SEED,
            )
            for _, groupe in frame.groupby("categorie", sort=True)
        ]
        frame = pd.concat(tirages).sort_values("id").reset_index(drop=True)
    return frame


def classifier_message(
    repondeur: Repondeur, message: str, few_shot: bool, cle: int
) -> dict[str, Any]:
    """Un message : appel, parsing, validation et relance éventuelle."""
    prompt = construire_prompt_utilisateur(message, few_shot)
    debut = time.perf_counter()
    prediction: PredictionLLM | None = None
    erreurs: list[str] = []
    tokens_entree = tokens_sortie = 0
    brut = ""
    tentatives = 0

    for tentative in range(1, MAX_TENTATIVES + 1):
        tentatives = tentative
        prompt_courant = prompt if tentative == 1 else prompt + RAPPEL_JSON
        try:
            brut, usage = repondeur.repondre(
                SYSTEM_PROMPT, prompt_courant, cle, message, tentative
            )
        except RuntimeError as exc:  # erreur réseau / HTTP : on compte et on continue
            erreurs.append(f"tentative {tentative} : appel impossible ({exc})")
            continue
        tokens_entree += usage["tokens_entree"]
        tokens_sortie += usage["tokens_sortie"]
        try:
            prediction = valider_reponse(brut)
            break
        except ReponseInvalide as exc:
            erreurs.append(f"tentative {tentative} : {exc}")

    return {
        "message": message,
        "categorie_reelle": None,
        "urgence_reelle": None,
        "sentiment_reel": None,
        "categorie": prediction.categorie if prediction else None,
        "urgence": prediction.urgence if prediction else None,
        "sentiment": prediction.sentiment if prediction else None,
        "confiance": prediction.confiance if prediction else None,
        "tentatives": tentatives,
        "erreurs": erreurs,
        "brut": brut[:300],
        "duree_s": time.perf_counter() - debut,
        "tokens_entree": tokens_entree,
        "tokens_sortie": tokens_sortie,
    }


def calculer_metriques(
    y_true: list[str], y_pred: list[str], etiquettes: list[str], rapport: bool = False
) -> dict[str, Any]:
    """Accuracy, moyennes macro et, si demandé, rapport détaillé par classe."""
    resultat: dict[str, Any] = {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=etiquettes, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=etiquettes, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=etiquettes, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, labels=etiquettes, average="weighted", zero_division=0)
        ),
    }
    if rapport:
        resultat["report"] = classification_report(
            y_true,
            y_pred,
            labels=etiquettes,
            target_names=etiquettes,
            digits=3,
            zero_division=0,
        )
    return resultat


def cout_local_pour_1000() -> dict[str, Any]:
    """Coût marginal d'un petit modèle local : électricité du CPU seulement."""
    kwh = PUISSANCE_W * (DUREE_INFERENCE_LOCALE_S * 1000) / 3600 / 1000
    return {
        "total_usd": round(kwh * PRIX_KWH_USD, 6),
        "hypothese": (
            f"{DUREE_INFERENCE_LOCALE_S} s par message à {PUISSANCE_W:.0f} W, "
            f"{PRIX_KWH_USD} USD/kWh ; matériel déjà amorti, hors temps ingénieur"
        ),
    }


def estimer_couts(tokens_entree: float, tokens_sortie: float) -> dict[str, Any]:
    """Coût pour 1 000 messages, par tarif de référence et pour un modèle local."""
    couts: dict[str, Any] = {}
    for nom, tarif in TARIFS_REFERENCE.items():
        entree = tokens_entree * 1000 / 1_000_000 * tarif["entree"]
        sortie = tokens_sortie * 1000 / 1_000_000 * tarif["sortie"]
        couts[nom] = {
            "entree_usd": round(entree, 4),
            "sortie_usd": round(sortie, 4),
            "total_usd": round(entree + sortie, 4),
            "note": tarif["note"],
        }
    couts["modèle local (électricité)"] = cout_local_pour_1000()
    return couts


def executer_evaluation(
    repondeur: Repondeur, donnees: pd.DataFrame, few_shot: bool
) -> dict[str, Any]:
    """Parcourt le jeu de test et agrège métriques, latence, coûts et fiabilité."""
    lignes: list[dict[str, Any]] = []
    for index, ligne in enumerate(donnees.itertuples(index=False)):
        resultat = classifier_message(repondeur, str(ligne.texte), few_shot, index)
        resultat["categorie_reelle"] = ligne.categorie
        resultat["urgence_reelle"] = ligne.urgence
        resultat["sentiment_reel"] = ligne.sentiment
        lignes.append(resultat)

    valides = [ligne for ligne in lignes if ligne["categorie"] is not None]
    if not valides:
        raise SystemExit("Aucune réponse valide : vérifier le backend et le prompt.")

    y_cat = [ligne["categorie_reelle"] for ligne in valides]
    y_urg = [ligne["urgence_reelle"] for ligne in valides]
    y_sen = [ligne["sentiment_reel"] for ligne in valides]
    p_cat = [ligne["categorie"] for ligne in valides]
    p_urg = [ligne["urgence"] for ligne in valides]
    p_sen = [ligne["sentiment"] for ligne in valides]

    durees = [ligne["duree_s"] for ligne in lignes]
    tokens_entree = statistics.fmean(ligne["tokens_entree"] for ligne in lignes)
    tokens_sortie = statistics.fmean(ligne["tokens_sortie"] for ligne in lignes)
    durees_triees = sorted(durees)
    rang_p95 = min(len(durees_triees) - 1, math.ceil(0.95 * len(durees_triees)) - 1)

    mode = "few_shot" if few_shot else "zero_shot"
    return {
        "prompt": mode,
        "description": (
            "consignes + 15 exemples annotés (3 par catégorie)"
            if few_shot
            else "consignes seules, sans exemple"
        ),
        "tokens_prompt": estimer_tokens(
            SYSTEM_PROMPT + construire_prompt_utilisateur("<message>", few_shot)
        ),
        "n_messages": len(lignes),
        "n_valides": len(valides),
        "fiabilite_json": {
            "taux_validation": round(len(valides) / len(lignes), 4),
            "messages_non_classes": len(lignes) - len(valides),
            "tentatives_moyennes": round(
                statistics.fmean(ligne["tentatives"] for ligne in lignes), 3
            ),
            "taux_reussite_premier_essai": round(
                sum(1 for ligne in lignes if ligne["tentatives"] == 1 and ligne["categorie"])
                / len(lignes),
                4,
            ),
            "erreurs": [erreur for ligne in lignes for erreur in ligne["erreurs"]][:10],
        },
        "categorie": calculer_metriques(y_cat, p_cat, CATEGORIES, rapport=True),
        "urgence": calculer_metriques(y_urg, p_urg, URGENCES),
        "sentiment": calculer_metriques(y_sen, p_sen, SENTIMENTS),
        "latence_s": {
            "moyenne": round(statistics.fmean(durees), 4),
            "mediane": round(statistics.median(durees), 4),
            "p95": round(durees_triees[rang_p95], 4),
            "min": round(min(durees), 4),
            "max": round(max(durees), 4),
            "totale": round(sum(durees), 2),
        },
        "tokens": {
            "entree_moyen": round(tokens_entree, 1),
            "sortie_moyen": round(tokens_sortie, 1),
            "source": "estimation (~4 caractères par token)"
            if isinstance(repondeur, SimulatedLLM)
            else "usage renvoyé par l'API",
        },
        "couts_pour_1000_messages": estimer_couts(tokens_entree, tokens_sortie),
        "exemples": [
            {
                "message": ligne["message"][:120],
                "attendu": ligne["categorie_reelle"],
                "obtenu": ligne["categorie"],
                "confiance": ligne["confiance"],
                "tentatives": ligne["tentatives"],
            }
            for ligne in lignes[:5]
        ],
    }


def lire_f1(path: Path, cle_modele: str | None = None) -> float | None:
    """Récupère le F1-macro de test d'un rapport JSON précédent, si présent."""
    if not path.exists():
        return None
    donnees = json.loads(path.read_text(encoding="utf-8"))
    if cle_modele is None:
        return donnees.get("test", {}).get("f1_macro")
    nom = donnees.get("best_model")
    if not nom:
        return None
    return donnees.get("models", {}).get(nom, {}).get("test", {}).get("f1_macro")


def afficher_prompts() -> None:
    """Imprime les prompts rendus (source de vérité pour docs/prompts.md)."""
    print("=" * 70)
    print("PROMPT SYSTEME (identique zero-shot / few-shot)")
    print("=" * 70)
    print(SYSTEM_PROMPT)
    print()
    print("=" * 70)
    print("PROMPT UTILISATEUR - ZERO-SHOT")
    print("=" * 70)
    print(construire_prompt_utilisateur("salam, chhal baqi 3lia f frais de scolarité?", False))
    print()
    print("=" * 70)
    print("PROMPT UTILISATEUR - FEW-SHOT")
    print("=" * 70)
    print(construire_prompt_utilisateur("salam, chhal baqi 3lia f frais de scolarité?", True))


def main(argv: list[str] | None = None) -> None:
    analyseur = argparse.ArgumentParser(
        description="Évaluation de l'approche LLM en prompting (routage EMSI)."
    )
    analyseur.add_argument(
        "--backend",
        choices=["auto", "simulation", "api"],
        default="auto",
        help="auto : API si une clé est présente, sinon simulation (défaut).",
    )
    analyseur.add_argument("--model", default=None, help="Nom du modèle pour --backend api.")
    analyseur.add_argument("--base-url", default=None, help="URL de base compatible OpenAI.")
    analyseur.add_argument("--limit", type=int, default=None, help="Échantillon du jeu de test.")
    analyseur.add_argument(
        "--modes",
        default="zero_shot,few_shot",
        help="Modes séparés par des virgules : zero_shot, few_shot.",
    )
    analyseur.add_argument("--afficher-prompts", action="store_true", help="Affiche les prompts et sort.")
    arguments = analyseur.parse_args(argv)

    if arguments.afficher_prompts:
        afficher_prompts()
        return

    modes = [mode.strip() for mode in arguments.modes.split(",") if mode.strip()]
    inconnus = set(modes) - {"zero_shot", "few_shot"}
    if inconnus:
        raise SystemExit(f"Modes inconnus : {sorted(inconnus)}")

    random.seed(SEED)
    REPORT_DIR.mkdir(exist_ok=True)

    donnees = charger_test(arguments.limit)
    repondeur = construire_repondeur(arguments.backend, arguments.model, arguments.base_url)

    print(f"Backend        : {repondeur.details['type']} — {repondeur.details['description']}")
    if repondeur.details["est_simulation"]:
        print(">>> SIMULATION : les métriques décrivent un répondeur simulé, pas un LLM réel.")
    print(f"Messages       : {len(donnees)} (jeu de test)")
    print()

    resultats: dict[str, Any] = {}
    for mode in modes:
        print(f"=== Mode {mode} ===")
        resultat = executer_evaluation(repondeur, donnees, few_shot=mode == "few_shot")
        resultats[mode] = resultat
        categorie = resultat["categorie"]
        print(
            f"Validés       : {resultat['n_valides']}/{resultat['n_messages']} "
            f"(1er essai : {resultat['fiabilite_json']['taux_reussite_premier_essai']:.1%})"
        )
        print(
            f"Catégorie     : accuracy={categorie['accuracy']:.3f} "
            f"F1-macro={categorie['f1_macro']:.3f}"
        )
        print(
            f"Urgence       : accuracy={resultat['urgence']['accuracy']:.3f} "
            f"F1-macro={resultat['urgence']['f1_macro']:.3f}"
        )
        print(
            f"Sentiment     : accuracy={resultat['sentiment']['accuracy']:.3f} "
            f"F1-macro={resultat['sentiment']['f1_macro']:.3f}"
        )
        print(
            f"Latence       : moyenne={resultat['latence_s']['moyenne']:.3f} s "
            f"p95={resultat['latence_s']['p95']:.3f} s"
        )
        for nom, cout in resultat["couts_pour_1000_messages"].items():
            print(f"Coût / 1000   : {cout['total_usd']:.4f} USD — {nom}")
        print()
        print(categorie["report"])

    comparaison = {
        "baseline_f1_macro": lire_f1(BASELINE_METRICS_PATH, cle_modele="baseline"),
        "camembert_f1_macro": lire_f1(CAMEMBERT_METRICS_PATH),
    }
    comparaison.update(
        {f"llm_{mode}_f1_macro": resultat["categorie"]["f1_macro"] for mode, resultat in resultats.items()}
    )

    charge = {
        "approche": "LLM en prompting (zero-shot / few-shot)",
        "seed": SEED,
        "backend": {
            "selection": arguments.backend,
            **repondeur.details,
        },
        "jeu": {
            "fichier": "data/processed/test.csv",
            "n_messages": len(donnees),
            "limite_demandee": arguments.limit,
        },
        "validation": {
            "schema": "PredictionLLM (pydantic.BaseModel)",
            "champs": list(PredictionLLM.model_fields),
            "valeurs_autorisees": ALLOWED,
            "max_tentatives": MAX_TENTATIVES,
            "normalisation": (
                "extraction du premier objet JSON (balises Markdown et texte "
                "parasite tolérés), libellés sans accent et en minuscules, "
                "synonymes limités, confiance acceptée en pourcentage"
            ),
        },
        "resultats": resultats,
        "comparaison_f1_macro_categorie": comparaison,
    }

    METRICS_PATH.write_text(
        json.dumps(charge, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== Comparaison F1-macro (catégorie) ===")
    for nom, valeur in comparaison.items():
        if valeur is not None:
            print(f"{nom:32s} : {valeur:.3f}")
    print()
    print(f"Métriques JSON : {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
