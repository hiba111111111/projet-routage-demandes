"""API de routage des demandes étudiantes de l'EMSI.

Le service expose le meilleur modèle du projet — CamemBERT fine-tuné, sauvegardé
dans `models/camembert/` — derrière deux endpoints :

- ``GET /health`` : vérifie que le service répond et indique quel modèle est
  réellement chargé ;
- ``POST /classify`` : classe un message étudiant sur les trois axes du projet
  (catégorie, urgence, sentiment) et renvoie un score de confiance.

La catégorie est prédite par le modèle. L'urgence et le sentiment, eux, sont
estimés par des heuristiques lexicales : le modèle n'a été entraîné que sur la
catégorie (partie 4), et ces deux axes restent des signaux d'aide au tri.

Si le dossier du modèle est absent ou illisible, l'API démarre quand même : elle
bascule sur un classifieur lexical de secours et le signale dans `/health` ainsi
que dans le champ ``modele_utilise`` de chaque réponse. Un service qui refuse de
démarrer pour un modèle manquant est inutilisable en démonstration ; un service
dégradé qui s'annonce comme tel l'est.

Lancement (depuis la racine du projet) :
    uvicorn api.main:app --port 8001 --reload
Documentation interactive : http://127.0.0.1:8001/docs
"""

from __future__ import annotations

import os
import re
import threading
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------

CATEGORIES: tuple[str, ...] = (
    "administratif",
    "pedagogique",
    "technique",
    "financier",
    "autre",
)

Categorie = Literal["administratif", "pedagogique", "technique", "financier", "autre"]
Urgence = Literal["faible", "moyenne", "elevee"]
Sentiment = Literal["positif", "neutre", "negatif"]

MAX_LENGTH = 128

RACINE = Path(__file__).resolve().parents[1]
# Variable d'environnement pratique pour tester le repli ou un autre modèle.
DOSSIER_MODELE = Path(os.environ.get("EMSI_MODEL_DIR", RACINE / "models" / "camembert"))

# ---------------------------------------------------------------------------
# Normalisation et heuristiques (urgence, sentiment, repli de catégorie)
# ---------------------------------------------------------------------------

MOTIFS_URGENCE_ELEVEE = (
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
)

MOTIFS_URGENCE_MOYENNE = (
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
)

MOTIFS_NEGATIF = (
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
)

MOTIFS_POSITIF = (
    "chokran",
    "remercier",
    "bravo",
    "satisfait",
    "excellent",
    "parfait",
    "bonne continuation",
)

# Lexique de secours : motifs -> (catégorie, poids). Volontairement court, il
# n'est utilisé que si le modèle est introuvable, et l'API l'annonce.
LEXIQUE_REPLI: tuple[tuple[str, str, float], ...] = (
    ("attestation", "administratif", 3),
    ("releve de notes", "administratif", 3),
    ("certificat", "administratif", 3),
    ("carte etudiante", "administratif", 3),
    ("duplicata", "administratif", 3),
    ("convention", "administratif", 3),
    ("stage", "administratif", 2),
    ("pfe", "administratif", 2),
    ("soutenance", "administratif", 2),
    ("diplome", "administratif", 2),
    ("inscription", "administratif", 2),
    ("emploi du temps", "pedagogique", 3),
    ("groupe de td", "pedagogique", 3),
    ("examen", "pedagogique", 3),
    ("rattrapage", "pedagogique", 3),
    ("cours", "pedagogique", 2),
    ("absence", "pedagogique", 2),
    ("professeur", "pedagogique", 2),
    ("tutorat", "pedagogique", 2),
    ("polycopie", "pedagogique", 2),
    ("note", "pedagogique", 1),
    ("mot de passe", "technique", 3),
    ("mot de pase", "technique", 3),
    ("wifi", "technique", 3),
    ("vpn", "technique", 3),
    ("plateforme", "technique", 3),
    ("projecteur", "technique", 3),
    ("imprimante", "technique", 3),
    ("salle info", "technique", 3),
    ("connexion", "technique", 2),
    ("ordinateur", "technique", 2),
    ("portail", "technique", 2),
    ("bug", "technique", 2),
    ("frais de scolarite", "financier", 3),
    ("paiement", "financier", 3),
    ("penalite", "financier", 3),
    ("echeancier", "financier", 3),
    ("solde", "financier", 3),
    ("montant", "financier", 2),
    ("facture", "financier", 2),
    ("versement", "financier", 2),
    ("bourse", "financier", 2),
    ("frais", "financier", 2),
)

MOTIFS_AUTRE = (
    "plusieurs",
    "qui contacter",
    "plusieurs services",
    "remercier",
    "remerciement",
    "rendez-vous",
    "evenement",
    "club",
    "sport",
    "restaurant",
    "transport",
    "je ne sais pas",
)


def sans_accent(texte: str) -> str:
    """Supprime les diacritiques (é → e) pour comparer les libellés."""
    decompose = unicodedata.normalize("NFD", texte)
    return "".join(caractere for caractere in decompose if unicodedata.category(caractere) != "Mn")


def motif_present(texte_normalise: str, motif: str) -> bool:
    """Cherche un motif sur mot entier dans un texte déjà normalisé."""
    return re.search(rf"\b{re.escape(sans_accent(motif).lower())}\b", texte_normalise) is not None


def heuristique_urgence(texte: str) -> Urgence:
    """Urgence estimée : blocage immédiat, gêne réelle, ou simple information."""
    normalise = sans_accent(texte).lower()
    if any(motif_present(normalise, motif) for motif in MOTIFS_URGENCE_ELEVEE):
        return "elevee"
    if any(motif_present(normalise, motif) for motif in MOTIFS_URGENCE_MOYENNE):
        return "moyenne"
    return "faible"


def heuristique_sentiment(texte: str) -> Sentiment:
    """Sentiment estimé à partir du lexique de mécontentement et de remerciement."""
    normalise = sans_accent(texte).lower()
    if any(motif_present(normalise, motif) for motif in MOTIFS_NEGATIF):
        return "negatif"
    if any(motif_present(normalise, motif) for motif in MOTIFS_POSITIF):
        return "positif"
    return "neutre"


def classer_lexical(texte: str) -> tuple[str, float]:
    """Catégorie de secours : score lexical normalisé, sans modèle entraîné.

    La confiance reste volontairement basse (≤ 0,80) : ce repli ne vaut pas une
    prédiction du modèle, et la réponse l'indique via ``modele_utilise``.
    """
    normalise = sans_accent(texte).lower()
    scores = {categorie: 0.0 for categorie in CATEGORIES}
    for motif, categorie, poids in LEXIQUE_REPLI:
        if motif_present(normalise, motif):
            scores[categorie] += poids
    for motif in MOTIFS_AUTRE:
        if motif_present(normalise, motif):
            scores["autre"] += 2

    classement = sorted(scores.items(), key=lambda element: element[1], reverse=True)
    meilleure, score = classement[0]
    _, second_score = classement[1]
    if score == 0:
        return "autre", 0.40
    if score == second_score:
        # Deux services à égalité : aucun ne domine, le message est ambigu.
        return "autre", 0.45
    total = sum(scores.values())
    return meilleure, round(min(0.80, 0.45 + 0.35 * score / total), 4)


# ---------------------------------------------------------------------------
# Schémas Pydantic
# ---------------------------------------------------------------------------

class TexteRequete(BaseModel):
    """Message étudiant à router."""

    model_config = ConfigDict(str_strip_whitespace=True)

    texte: str = Field(
        min_length=1,
        max_length=5000,
        description="Message reçu de l'étudiant (français, darija ou arabizi).",
        examples=["bonjour, je n'arrive pas à me connecter au wifi de l'école, c'est urgent"],
    )


class ReponseClassification(BaseModel):
    """Résultat du routage : les trois axes et le score de confiance."""

    categorie: Categorie = Field(description="Service compétent pour la demande.")
    urgence: Urgence = Field(description="Niveau d'urgence estimé du message.")
    sentiment: Sentiment = Field(description="Ton général du message.")
    confiance: float = Field(
        ge=0.0,
        le=1.0,
        description="Confiance dans la catégorie prédite (probabilité du modèle).",
    )
    modele_utilise: str = Field(description="Modèle réellement employé pour la prédiction.")


class EtatModele(BaseModel):
    """État du modèle chargé par le service."""

    mode: Literal["camembert", "repli_lexical"] = Field(
        description="`camembert` si le modèle fine-tuné est chargé, `repli_lexical` sinon."
    )
    modele_utilise: str
    dossier: str
    device: str
    categories: list[str]
    avertissement: str | None = Field(
        default=None, description="Raison du repli, `None` quand le modèle est chargé."
    )


class ReponseSante(BaseModel):
    """Réponse de `/health`."""

    statut: Literal["ok", "degrade"]
    modele: EtatModele


# ---------------------------------------------------------------------------
# Chargement et inférence
# ---------------------------------------------------------------------------

class Classificateur:
    """Enveloppe le modèle CamemBERT, avec repli lexical si le modèle manque."""

    def __init__(
        self,
        modele: Any | None = None,
        tokenizer: Any | None = None,
        etiquettes: tuple[str, ...] = CATEGORIES,
        mode: Literal["camembert", "repli_lexical"] = "camembert",
        dossier: Path = DOSSIER_MODELE,
        avertissement: str | None = None,
    ) -> None:
        self.modele = modele
        self.tokenizer = tokenizer
        self.etiquettes = etiquettes
        self.mode = mode
        self.dossier = dossier
        self.avertissement = avertissement
        # Une seule inférence à la fois : PyTorch n'a aucun intérêt à paralléliser
        # des requêtes unitaires sur CPU, et le verrou évite les pics mémoire.
        self.verrou = threading.Lock()

    @property
    def modele_utilise(self) -> str:
        """Libellé du modèle, tel qu'exposé dans les réponses."""
        if self.mode == "camembert":
            return f"camembert-base fine-tuné ({self.dossier.name})"
        return "repli lexical (modèle indisponible)"

    @property
    def device(self) -> str:
        """Périphérique d'inférence, `cpu` en repli."""
        if self.modele is None:
            return "cpu"
        return str(next(self.modele.parameters()).device)

    @classmethod
    def charger(cls, dossier: Path = DOSSIER_MODELE) -> "Classificateur":
        """Charge le modèle fine-tuné, ou renvoie un classificateur de secours."""
        if not (dossier / "model.safetensors").exists():
            return cls(
                mode="repli_lexical",
                dossier=dossier,
                avertissement=(
                    f"Aucun modèle trouvé dans {dossier} : classifieur lexical de secours. "
                    "Lancer `python src/train_camembert.py` pour entraîner le modèle."
                ),
            )
        try:
            tokenizer = PreTrainedTokenizerFast.from_pretrained(dossier)
            # `tokenizer.json` ne déclare pas toujours le pad_token de la classe lente.
            if tokenizer.pad_token is None:
                tokenizer.pad_token = "<pad>"
            modele = AutoModelForSequenceClassification.from_pretrained(dossier)
            modele.config.pad_token_id = tokenizer.pad_token_id
            modele.eval()
        except Exception as exc:  # modèle corrompu, dépendance manquante, etc.
            return cls(
                mode="repli_lexical",
                dossier=dossier,
                avertissement=f"Chargement impossible ({type(exc).__name__}: {exc}) : repli lexical.",
            )

        # `save_pretrained` conserve les étiquettes génériques LABEL_0..4 : on se
        # fie à l'ordre des classes utilisé pendant l'entraînement.
        etiquettes = tuple(
            modele.config.id2label[index] for index in range(len(CATEGORIES))
        )
        if set(etiquettes) != set(CATEGORIES):
            etiquettes = CATEGORIES
        return cls(modele=modele, tokenizer=tokenizer, etiquettes=etiquettes, dossier=dossier)

    def predire(self, texte: str) -> tuple[str, float]:
        """Renvoie (catégorie, confiance) pour un message."""
        if self.mode != "camembert" or self.modele is None or self.tokenizer is None:
            return classer_lexical(texte)

        with self.verrou, torch.inference_mode():
            encoded = self.tokenizer(
                texte,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            logits = self.modele(**encoded).logits[0]
            probabilites = torch.softmax(logits, dim=-1).tolist()

        index = max(range(len(probabilites)), key=probabilites.__getitem__)
        return self.etiquettes[index], round(float(probabilites[index]), 4)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Charge le modèle au démarrage : l'API répond toujours, même dégradée."""
    classificateur = Classificateur.charger()
    app.state.classificateur = classificateur
    if classificateur.avertissement:
        print(f"[API] AVERTISSEMENT : {classificateur.avertissement}")
    else:
        print(f"[API] Modèle chargé : {classificateur.modele_utilise} ({classificateur.device})")
    yield
    app.state.classificateur = None


app = FastAPI(
    title="API de Routage des Demandes EMSI",
    version="1.0.0",
    description=(
        "Classification des demandes étudiantes de l'EMSI : catégorie de routage "
        "(CamemBERT fine-tuné), urgence et sentiment (heuristiques lexicales)."
    ),
    lifespan=lifespan,
)


def obtenir_classificateur(request: Request) -> Classificateur:
    """Récupère le classificateur chargé, ou répond 503 s'il ne l'est pas."""
    classificateur = getattr(request.app.state, "classificateur", None)
    if classificateur is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non initialisé : le service est en cours de démarrage.",
        )
    return classificateur


@app.get(
    "/health",
    response_model=ReponseSante,
    summary="État du service et du modèle",
    tags=["système"],
)
def health(request: Request) -> ReponseSante:
    """Vérifie que le service répond et indique le modèle réellement chargé."""
    classificateur = obtenir_classificateur(request)
    return ReponseSante(
        statut="ok" if classificateur.mode == "camembert" else "degrade",
        modele=EtatModele(
            mode=classificateur.mode,
            modele_utilise=classificateur.modele_utilise,
            dossier=str(classificateur.dossier),
            device=classificateur.device,
            categories=list(classificateur.etiquettes),
            avertissement=classificateur.avertissement,
        ),
    )


@app.post(
    "/classify",
    response_model=ReponseClassification,
    summary="Classe un message étudiant",
    tags=["classification"],
)
def classify(requete: TexteRequete, request: Request) -> ReponseClassification:
    """Prédit la catégorie, l'urgence, le sentiment et la confiance d'un message."""
    classificateur = obtenir_classificateur(request)
    categorie, confiance = classificateur.predire(requete.texte)
    return ReponseClassification(
        categorie=categorie,
        urgence=heuristique_urgence(requete.texte),
        sentiment=heuristique_sentiment(requete.texte),
        confiance=confiance,
        modele_utilise=classificateur.modele_utilise,
    )
