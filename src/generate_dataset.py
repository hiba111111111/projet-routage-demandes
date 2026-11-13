"""Génération du corpus synthétique de demandes étudiantes (EMSI).

Le script produit 500 messages annotés (catégorie, urgence, sentiment) sans
aucune donnée personnelle réelle : les noms et matricules sont remplacés par
des placeholders ([NOM], [MATRICULE]).

Les étiquettes ne sont pas tirées au hasard : chaque intention porte une
urgence et un sentiment par défaut, et les marqueurs de temps / de ton
ajoutés au message mettent les étiquettes à jour en conséquence.

Sorties :
    data/raw/dataset.csv           corpus complet nettoyé et dédupliqué
    data/processed/train.csv       70 % (350 messages)
    data/processed/val.csv         15 % (75 messages)
    data/processed/test.csv        15 % (75 messages)

Usage :
    python src/generate_dataset.py
"""

from __future__ import annotations

import random
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Paramètres du cadrage
# ---------------------------------------------------------------------------

SEED = 42
N_MESSAGES = 500
TARGET_DISTRIBUTION = {
    "administratif": 145,
    "pedagogique": 130,
    "technique": 110,
    "financier": 75,
    "autre": 40,
}
# 27 % environ de messages mêlant français, darija et arabizi.
MIXED_SHARE = 0.27
# Part de messages très courts (une ligne, sans formule d'usage).
SHORT_SHARE = 0.18

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Vocabulaire de remplissage
# ---------------------------------------------------------------------------

SLOTS = {
    "NOM": "[NOM]",
    "MATRICULE": "[MATRICULE]",
    "FILIERE": "Génie Informatique",
    "MODULE": "Analyse 3",
    "SALLE": "B12",
    "GROUPE": "TD2",
    "BLOC": "bloc B",
    "DATE": "vendredi",
    "MONTANT": "4 500 DH",
    "SEMESTRE": "S3",
}

POOLS = {
    "FILIERE": [
        "Génie Informatique",
        "Génie Civil",
        "Génie Électrique",
        "Finance et Comptabilité",
        "Marketing et Commerce",
        "Data Science",
    ],
    "MODULE": [
        "Analyse 3",
        "Java",
        "Réseaux",
        "Base de données",
        "Comptabilité",
        "Marketing",
        "Anglais",
        "Probabilités",
        "Systèmes d'exploitation",
        "Gestion de projet",
    ],
    "SALLE": ["B12", "A203", "C104", "Amphi 2"],
    "GROUPE": ["TD1", "TD2", "TD3", "groupe 2", "groupe 4"],
    "BLOC": ["bloc A", "bloc B", "bloc C", "bloc D"],
    "DATE": [
        "vendredi",
        "lundi prochain",
        "le 20/11",
        "avant la fin du mois",
        "jeudi",
        "le 5 décembre",
    ],
    "MONTANT": ["4 500 DH", "7 200 DH", "2 800 DH", "12 000 DH"],
    "SEMESTRE": ["S1", "S2", "S3", "S4", "S5", "S6"],
}

# Formules d'usage
GREETINGS_FR = [
    "Bonjour,",
    "Bonjour Madame, Monsieur,",
    "Madame, Monsieur,",
    "Bonsoir,",
    "slt",
    "bsr",
    "Salut,",
]
GREETINGS_DARIJA = [
    "salam,",
    "salam 3likom,",
    "bsr,",
    "salam,",
    "",
]
MIX_TAILS = [
    "3afak",
    "3afak choufou m3ana",
    "safi chokran",
    "allah ykhellik",
    "bghit jawab daba",
    "wach momkin?",
    "merci bzaf",
    "3afak jawbouni",
]

# Marqueurs de temps (urgence)
URG_ELEVEE_FR = [
    "C'est urgent, merci de me répondre aujourd'hui.",
    "Je dois régler ça avant demain.",
    "Je suis bloqué et l'échéance est vendredi.",
    "Merci de traiter ma demande en priorité, la date limite est demain.",
    "Je ne peux plus avancer sans votre retour aujourd'hui.",
]
URG_MOYENNE_FR = [
    "Merci de me répondre cette semaine.",
    "Je souhaiterais une réponse avant la fin de la semaine.",
    "Pouvez-vous me confirmer cela dans les prochains jours ?",
]
URG_ELEVEE_MIX = [
    "3afak bzerba",
    "bghit jawab lyoum",
    "3ndi deadline lyoum",
    "safi 3afak choufha daba",
]

# Marqueurs de ton (sentiment)
NEG_MARKERS_FR = [
    "Aucune réponse depuis deux semaines, c'est inadmissible.",
    "Je suis vraiment déçu par le manque de suivi.",
    "C'est la troisième fois que j'écris et personne ne réagit.",
    "Franchement, ce n'est pas normal de laisser les étudiants sans réponse.",
    "Je commence à en avoir marre de relancer sans cesse.",
]
POS_MARKERS_FR = [
    "Merci beaucoup pour votre aide.",
    "Merci d'avance, bonne journée à vous.",
    "Je vous remercie pour votre retour.",
    "Merci pour votre disponibilité.",
]
NEG_MARKERS_MIX = [
    "wallah ma m3qoul hadchi",
    "hadchi ma mzyan, 3afak",
    "chhal men merra w ana kansowel",
]
POS_MARKERS_MIX = [
    "chokran bzaf 3la l'aide",
    "merci bzaf, bonne journée",
]


def intent(variants: list[str], urgence: str, sentiment: str) -> dict:
    """Décrit une intention : formulations possibles et étiquettes par défaut."""
    return {"variants": variants, "urgence": urgence, "sentiment": sentiment}


# ---------------------------------------------------------------------------
# Intentions par catégorie (français)
# ---------------------------------------------------------------------------

FRENCH_INTENTS: dict[str, list[dict]] = {
    "administratif": [
        intent(
            [
                "je souhaiterais obtenir une attestation de scolarité pour mon dossier de visa.",
                "pouvez-vous me préparer une attestation de scolarité ? Je passerai la récupérer au service scolarité.",
                "j'ai besoin d'une attestation de scolarité pour un dossier administratif, quelle est la procédure ?",
                "ma banque me demande une attestation de scolarité, comment faire la demande ?",
                "je voudrais une attestation d'inscription pour la CAF, merci de m'indiquer les pièces à fournir.",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "je voudrais récupérer mon relevé de notes du semestre dernier.",
                "est-il possible d'obtenir un relevé de notes officiel signé et cacheté ?",
                "mon relevé de notes comporte une erreur sur la note du module {MODULE}, pouvez-vous vérifier ?",
                "j'ai besoin d'un duplicata de mon relevé de notes, mon original a été perdu.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "j'ai perdu ma carte étudiante, comment obtenir un duplicata ?",
                "ma carte étudiante ne fonctionne plus à l'entrée, je viens de {FILIERE}.",
                "je n'ai pas encore reçu ma carte étudiante pour cette année, je suis en {SEMESTRE}.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "il me manque une pièce dans mon dossier d'inscription, pouvez-vous me dire laquelle ?",
                "je souhaite changer de filière pour la prochaine rentrée, quelle est la démarche ?",
                "je n'arrive pas à finaliser ma réinscription en ligne, mon dossier reste incomplet.",
                "la date limite d'inscription approche, mon dossier est encore en attente de validation.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "je dois déposer ma convention de stage, est-ce que le service est ouvert {DATE} ?",
                "ma convention de PFE attend une signature depuis deux semaines.",
                "je voudrais déposer mon dossier de PFE, quelles sont les pièces demandées ?",
                "mon entreprise de stage attend la convention signée pour commencer le stage.",
                "comment obtenir l'attestation de stage après la fin de mon PFE ?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "à quelle date est prévue la soutenance de mon PFE ?",
                "je souhaiterais connaître le calendrier des soutenances de PFE de {FILIERE}.",
                "mon nom n'apparaît pas dans la liste des soutenances de PFE, pouvez-vous vérifier ?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "je dois fournir un certificat de scolarité à mon employeur, pouvez-vous me l'établir ?",
                "il me faut un document officiel prouvant mon inscription pour un dossier de bourse d'études.",
                "je prépare un dossier de visa étudiant et j'ai besoin d'un certificat d'inscription.",
            ],
            "faible",
            "neutre",
        ),
    ],
    "pedagogique": [
        intent(
            [
                "pourriez-vous m'indiquer la date de l'examen du module {MODULE} ?",
                "quand aura lieu le contrôle continu de {MODULE} pour le groupe {GROUPE} ?",
                "je voudrais connaître le calendrier des examens du semestre {SEMESTRE}.",
                "la date de l'examen de {MODULE} a-t-elle été modifiée ?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "comment s'inscrire à la session de rattrapage du module {MODULE} ?",
                "je souhaite passer le rattrapage de {MODULE}, quelle est la procédure ?",
                "les dates des rattrapages du semestre {SEMESTRE} sont-elles déjà publiées ?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "je voudrais consulter ma copie du module {MODULE}, comment faire la demande ?",
                "je conteste la note obtenue en {MODULE}, quelle est la procédure de recours ?",
                "ma note de {MODULE} n'apparaît pas sur le portail, pouvez-vous vérifier ?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "mon emploi du temps du groupe {GROUPE} n'est pas à jour sur le portail.",
                "serait-il possible de changer de groupe de TD pour {MODULE} ?",
                "l'emploi du temps affiché en {SEMESTRE} indique une salle qui n'existe pas.",
                "les horaires du cours de {MODULE} ont changé mais rien n'a été communiqué.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "le professeur de {MODULE} n'est pas venu depuis deux semaines et personne ne répond.",
                "le cours de {MODULE} n'a pas été assuré {DATE}, sera-t-il rattrapé ?",
                "aucun enseignant n'est présent pour le TD de {MODULE} du groupe {GROUPE}.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "les supports du cours de {MODULE} ne sont pas disponibles sur la plateforme.",
                "pourrais-je avoir le polycopié du cours de {MODULE} ?",
                "les slides du dernier cours de {MODULE} n'ont pas été publiées.",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "je ne comprends pas la partie du cours de {MODULE} sur les exercices, pouvez-vous m'orienter ?",
                "vers qui puis-je me tourner pour un soutien en {MODULE} ?",
                "j'ai des difficultés en {MODULE} et je voudrais savoir s'il existe des séances de tutorat.",
            ],
            "faible",
            "neutre",
        ),
    ],
    "technique": [
        intent(
            [
                "le wifi ne fonctionne plus dans le {BLOC} depuis ce matin.",
                "je n'arrive pas à me connecter au réseau wifi de l'école avec mon téléphone.",
                "la connexion coupe sans arrêt dans la salle {SALLE}.",
                "le wifi du {BLOC} est très lent, impossible de suivre un cours en ligne.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "mon mot de passe du portail étudiant ne fonctionne plus depuis ce matin.",
                "je suis bloqué hors de mon compte étudiant, la réinitialisation ne marche pas.",
                "j'ai oublié mon mot de passe et je ne peux plus consulter mes notes.",
                "mon compte a été bloqué après plusieurs tentatives de connexion.",
            ],
            "elevee",
            "neutre",
        ),
        intent(
            [
                "la plateforme e-learning ne s'ouvre pas, j'ai un devoir à rendre {DATE}.",
                "je n'arrive pas à déposer mon devoir sur la plateforme, le bouton reste inactif.",
                "les vidéos de cours ne se chargent pas sur la plateforme.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "mon adresse e-mail institutionnelle ne reçoit plus aucun message.",
                "je n'arrive pas à accéder à ma boîte mail étudiante, identifiants refusés.",
                "mes e-mails importants partent en erreur, je dois envoyer un dossier {DATE}.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "l'imprimante de la salle informatique est en panne.",
                "je voudrais réserver un poste informatique pour un projet, quelle est la procédure ?",
                "le poste de la salle {SALLE} redémarre tout seul.",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "je n'arrive pas à installer le VPN de l'école sur mon ordinateur.",
                "le VPN se déconnecte toutes les cinq minutes.",
                "impossible d'accéder aux ressources internes depuis chez moi malgré le VPN.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "le projecteur de la salle {SALLE} ne s'allume pas, le cours commence dans dix minutes.",
                "le vidéoprojecteur affiche un écran bleu depuis le début du cours.",
                "le son de la salle {SALLE} ne fonctionne pas pour la présentation.",
            ],
            "elevee",
            "neutre",
        ),
        intent(
            [
                "je n'arrive pas à activer la licence du logiciel demandé pour le module {MODULE}.",
                "le logiciel installé en salle informatique refuse mon identifiant.",
                "où puis-je télécharger les logiciels gratuits prévus pour ma filière ?",
            ],
            "faible",
            "neutre",
        ),
    ],
    "financier": [
        intent(
            [
                "je voudrais connaître le montant restant à payer sur mes frais de scolarité.",
                "pouvez-vous m'indiquer le solde de mon compte étudiant ?",
                "combien me reste-t-il à régler pour cette année universitaire ?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "le paiement en ligne de mes frais ne passe pas, le site affiche une erreur.",
                "j'ai essayé de payer par carte plusieurs fois mais le paiement est refusé.",
                "je dois régler mes frais avant {DATE} mais la plateforme de paiement bug.",
            ],
            "elevee",
            "neutre",
        ),
        intent(
            [
                "j'ai payé mes frais {DATE} mais je n'ai toujours pas reçu le reçu.",
                "je voudrais une quittance de paiement pour mon dossier de bourse.",
                "le reçu téléchargé sur le portail ne correspond pas au montant payé.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "serait-il possible de mettre en place un échéancier pour mes frais de scolarité ?",
                "je souhaite payer en trois fois, quelle est la procédure ?",
                "mon échéancier indique une date de paiement erronée, pouvez-vous corriger ?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "ma bourse n'a pas été versée ce mois-ci, pouvez-vous vérifier ?",
                "comment savoir si mon dossier de bourse a été accepté ?",
                "les frais de scolarité des boursiers sont-ils déduits automatiquement ?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "je voudrais demander le remboursement d'un trop-payé sur mes frais.",
                "j'ai payé deux fois le même montant par erreur, comment obtenir le remboursement ?",
                "le remboursement de mon désistement n'est toujours pas arrivé.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "j'ai reçu une pénalité de retard alors que j'avais payé à temps.",
                "comment éviter les pénalités sur mon prochain versement ?",
                "la pénalité appliquée sur mon compte ne correspond pas au montant annoncé.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "je dois payer depuis l'étranger, quelles sont les coordonnées bancaires de l'école ?",
                "mon virement international est bloqué, pouvez-vous confirmer le bénéficiaire ?",
                "le virement effectué par mes parents n'apparaît pas dans mon dossier.",
            ],
            "moyenne",
            "neutre",
        ),
    ],
    "autre": [
        intent(
            [
                "j'ai une question par rapport à mon dossier, pouvez-vous me dire à qui m'adresser ?",
                "bonjour, je ne sais pas à quel service écrire pour ma situation.",
                "pouvez-vous me mettre en contact avec la personne qui suit mon dossier ?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "je voudrais savoir s'il est possible de visiter l'école avec mon frère qui envisage de s'inscrire.",
                "ma sœur souhaite avoir des informations sur les formations, qui peut la recevoir ?",
                "est-ce que l'école organise des journées portes ouvertes cette année ?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "je représente une entreprise et je souhaiterais proposer un partenariat avec l'école.",
                "je vous envoie ma candidature spontanée pour un poste d'enseignant vacataire.",
                "notre association souhaite organiser une conférence dans votre établissement.",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "je souhaiterais obtenir un rendez-vous avec la direction pour un sujet personnel.",
                "est-il possible de rencontrer le directeur des études cette semaine ?",
                "à qui dois-je demander un rendez-vous pour évoquer ma situation ?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "j'ai un problème, pouvez-vous m'aider ?",
                "bonjour, j'ai besoin d'une information urgente concernant ma situation.",
                "je vous écris car je ne trouve pas de solution à mon problème.",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "je tenais simplement à remercier l'équipe pour son accueil cette semaine.",
                "merci pour votre réactivité sur ma demande précédente.",
                "bonjour, je voulais vous dire que tout s'est bien passé, merci.",
            ],
            "faible",
            "positif",
        ),
        intent(
            [
                "je souhaite proposer un événement étudiant dans le hall de l'école.",
                "est-ce que je peux afficher une annonce pour un club étudiant sur le tableau ?",
                "notre groupe de musique cherche une salle pour répéter le week-end.",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "j'ai plusieurs demandes en même temps et je ne sais pas laquelle traiter en premier.",
                "mon message concerne à la fois mes notes et mon paiement, je ne sais pas qui contacter.",
                "je vous écris pour un sujet qui touche plusieurs services à la fois.",
            ],
            "moyenne",
            "neutre",
        ),
    ],
}

# ---------------------------------------------------------------------------
# Messages très courts (une ligne, style SMS)
# ---------------------------------------------------------------------------

SHORT_INTENTS: dict[str, list[dict]] = {
    "administratif": [
        intent(
            ["att scolarité svp", "attestation scolarité svp", "certificat de scolarité svp"],
            "moyenne",
            "neutre",
        ),
        intent(
            ["duplicata carte etudiante svp", "carte etudiante perdue, duplicata ?"],
            "moyenne",
            "neutre",
        ),
        intent(
            ["convention pfe a signer svp", "dossier pfe a deposer ou ?"],
            "elevee",
            "neutre",
        ),
        intent(
            ["releve de notes S{SEMESTRE} svp", "releve notes S{SEMESTRE} ?"],
            "faible",
            "neutre",
        ),
    ],
    "pedagogique": [
        intent(
            ["date rattrapage {MODULE} ?", "rattrapage {MODULE} quand ?"],
            "moyenne",
            "neutre",
        ),
        intent(["edt S{SEMESTRE} svp", "emploi du temps S{SEMESTRE} ?"], "faible", "neutre"),
        intent(
            ["note {MODULE} introuvable", "ma note {MODULE} n'apparait pas"],
            "moyenne",
            "neutre",
        ),
        intent(
            ["changement groupe TD possible ?", "passer en {GROUPE} svp"],
            "faible",
            "neutre",
        ),
    ],
    "technique": [
        intent(["wifi HS {BLOC}", "wifi {BLOC} ne marche pas"], "moyenne", "neutre"),
        intent(["mdp portail bloqué svp", "mot de passe portail HS"], "elevee", "neutre"),
        intent(["moodle ne marche pas", "plateforme e-learning down"], "moyenne", "neutre"),
        intent(["acces salle info ?", "salle info ouverte ?"], "faible", "neutre"),
    ],
    "financier": [
        intent(["solde frais svp", "combien je dois encore ?"], "faible", "neutre"),
        intent(["recu paiement introuvable", "recu frais pas recu"], "moyenne", "neutre"),
        intent(["echeancier S{SEMESTRE} ?", "paiement en 3 fois possible ?"], "moyenne", "neutre"),
        intent(["bourse quand ?", "versement bourse quand ?"], "faible", "neutre"),
    ],
    "autre": [
        intent(["bonjour, question svp", "j'ai une question svp"], "faible", "neutre"),
        intent(["a qui m adresser ?", "qui contacter svp ?"], "faible", "neutre"),
        intent(["rdv direction ?", "rendez-vous direction svp"], "moyenne", "neutre"),
        intent(["info dossier", "info sur mon dossier"], "faible", "neutre"),
    ],
}

# ---------------------------------------------------------------------------
# Intentions en darija / arabizi (mélange de langues)
# ---------------------------------------------------------------------------

MIXED_INTENTS: dict[str, list[dict]] = {
    "administratif": [
        intent(
            [
                "salam, bghit attestation de scolarité 3afak, 3ndi dossier",
                "bsr, bghit attestation scolarité bach nkemmel dossier",
                "salam 3likom, wach momkin attestation d'inscription?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "bsr, wach khrej convention de stage? bghitha bzerba",
                "salam, convention pfe dyali mazal ma tsignatch",
            ],
            "elevee",
            "neutre",
        ),
        intent(
            [
                "salam, wach momkin duplicata carte etudiante? carte dya3li",
                "3afak bghit duplicata carte, carte dya3t liya",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "3afak bghit relevé de notes S{SEMESTRE} bach nkemmel dossier",
                "salam, wach khrej relevé de notes dyal S{SEMESTRE}?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "salam, dossier PFE dyali mazal ma tsigna, chnou ndir?",
                "bsr, wach khrej emploi du temps? bghit n3ref date soutenance",
                "salam, convention de stage dyali f entreprise, wach khessni nji l'ecole?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "salam, wach inscription mazala mahloula? bghit ndeposer dossier",
                "3afak, wach khrej liste inscription? dyal [MATRICULE]",
            ],
            "moyenne",
            "neutre",
        ),
    ],
    "pedagogique": [
        intent(
            [
                "salam, wach khrej emploi du temps? bghit n3ref groupe dyal {MODULE}",
                "3afak wach khrej emploi du temps S{SEMESTRE}",
                "bsr, edt dyal S{SEMESTRE} mazal ma khrejch?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "bsr, note dyal {MODULE} mazala ma bantch f portail",
                "salam, chhal jat note dyal {MODULE}?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "salam, prof dyal {MODULE} ma jaach had simana, chnou ndir?",
                "3afak, cours dyal {MODULE} ma kaynach had l simana",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "3afak wach momkin nbeddel groupe TD? {GROUPE} ma kaynach m3a l'emploi du temps",
                "salam, bghit nbeddel groupe dyal {MODULE}, wach momkin?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "salam, wach rattrapage dyal {MODULE} kayn? 3ndi exam b3id",
                "bsr, emta rattrapage dyal {MODULE}?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "bsr, wach momkin t3tiwna les supports dyal {MODULE}?",
                "salam, supports dyal {MODULE} ma kayninch f plateforme",
            ],
            "faible",
            "neutre",
        ),
    ],
    "technique": [
        intent(
            [
                "wifi makaykhdemch f {BLOC}, 3afak choufou m3ana",
                "salam, wifi dyal {BLOC} ma kaykhdemch",
                "bsr, connexion wifi khayba f salle {SALLE}",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "salam, mot de passe dyal portail ma khdamch, bghit nchouf les notes",
                "bsr, compte dyal [MATRICULE] bloqué, 3afak aide",
            ],
            "elevee",
            "neutre",
        ),
        intent(
            [
                "bsr, plateforme e-learning ma katftahch, 3ndi devoir lyoum",
                "salam, devoir ma bghach yt3la f plateforme",
            ],
            "elevee",
            "neutre",
        ),
        intent(
            [
                "salam, email institutionnel dyal [MATRICULE] bloqué, 3afak aide",
                "bsr, mail dyal l'ecole ma kaywslch",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "3afak, imprimante dyal salle info ma khdamach",
                "salam, poste dyal salle {SALLE} ma kaykhdemch",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "salam, VPN ma kaytnasabch, bghit nkhdem men dar",
                "bsr, VPN kayt9te3 bzaf",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "bsr, projecteur dyal salle {SALLE} ma khdamch, 3ndna cours daba",
                "salam, son dyal salle {SALLE} ma kaykhdemch",
            ],
            "elevee",
            "neutre",
        ),
    ],
    "financier": [
        intent(
            [
                "salam, chhal baqi 3lia f frais de scolarité?",
                "3afak, solde dyal frais dyal [MATRICULE] chhal?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "bsr, khallast frais walakin recu ma wslach",
                "salam, paiement en ligne ma khdamch, bghit nkhalles avant {DATE}",
            ],
            "elevee",
            "neutre",
        ),
        intent(
            [
                "salam, wach bourse dyal had l3am mazala ma t3tiyatch?",
                "3afak, bourse dyal S{SEMESTRE} emta katkhrej?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "salam, bghit echeancier dyal frais, 3afak",
                "3afak, wach momkin nkhalles f 3 fois?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "bsr, remboursement dyal {MONTANT} mazal ma wslch",
                "salam, khallast b joj marrat b ghalat, bghit remboursement",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "3afak, wach momkin nkhalles b virement men lkherij?",
                "salam, RIB dyal l'ecole chno howa? bghit nviri men barra",
            ],
            "moyenne",
            "neutre",
        ),
    ],
    "autre": [
        intent(
            [
                "salam, bghit ghir n3ref chkoun nqder nkellem 3la dossier dyali",
                "bsr, ma3reftch chkoun nssowel 3la dossier dyali",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "bsr, wach momkin nzour l'ecole m3a khoya? bghit n3ref l'offre",
                "salam, khoya bghit y9ra f l'ecole, wach momkin visite?",
            ],
            "faible",
            "neutre",
        ),
        intent(
            [
                "salam, 3ndi so2al 3am, ma3reftch chkoun nsowel",
                "bsr, had l'email machi l'service li khess, 3afak orientiwli",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "salam, bghit rendez-vous m3a la direction, sujet khass",
                "3afak, wach momkin rdv m3a l'administration?",
            ],
            "moyenne",
            "neutre",
        ),
        intent(
            [
                "salam, 3ndi mochkil w ma3reftch chkoun y3awenni",
                "bsr, bghit ghir chi jawab 3la mochkil dyali, 3afak",
            ],
            "moyenne",
            "neutre",
        ),
    ],
}

# ---------------------------------------------------------------------------
# Transformations de surface (bruit réaliste)
# ---------------------------------------------------------------------------

ABBREVIATIONS = [
    (r"\bs'il vous plaît\b", "svp"),
    (r"\bs'il te plaît\b", "stp"),
    (r"\bemploi du temps\b", "edt"),
    (r"\bbonsoir\b", "bsr"),
    (r"\bsalut\b", "slt"),
    (r"\bprojet de fin d'études\b", "pfe"),
    (r"\battestation\b", "att"),
    (r"\brendez-vous\b", "rdv"),
]


def fill(rng: random.Random, template: str) -> str:
    """Remplace les placeholders {MODULE}, {SALLE}, ... par des valeurs."""
    values = dict(SLOTS)
    for key, pool in POOLS.items():
        values[key] = rng.choice(pool)
    return template.format(**values)


def strip_accents(text: str) -> str:
    """Supprime les accents, comme un étudiant qui écrit vite."""
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text)
        if unicodedata.category(char) != "Mn"
    )


def apply_abbreviations(rng: random.Random, text: str) -> str:
    for pattern, short in ABBREVIATIONS:
        if rng.random() < 0.5:
            text = re.sub(pattern, short, text, flags=re.IGNORECASE)
    return text


def add_typo(rng: random.Random, text: str) -> str:
    """Introduit une faute de frappe dans un mot (jamais dans un placeholder)."""
    words = text.split()
    candidates = [
        i
        for i, word in enumerate(words)
        if len(word) >= 5 and word.isalpha() and "[" not in word
    ]
    if not candidates:
        return text
    index = rng.choice(candidates)
    word = words[index]
    operation = rng.choice(["swap", "drop", "double"])
    position = rng.randrange(1, len(word) - 2)
    if operation == "swap":
        chars = list(word)
        chars[position], chars[position + 1] = chars[position + 1], chars[position]
        words[index] = "".join(chars)
    elif operation == "drop":
        words[index] = word[:position] + word[position + 1 :]
    else:
        words[index] = word[:position] + word[position] * 2 + word[position + 1 :]
    return " ".join(words)


def normalize(text: str) -> str:
    """Normalise les espaces et la ponctuation avant sauvegarde."""
    text = text.replace("’", "'")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()


def degrade(rng: random.Random, text: str, mixed: bool) -> str:
    """Applique abréviations, minuscules, perte d'accents et fautes de frappe."""
    if rng.random() < 0.45:
        text = apply_abbreviations(rng, text)
    if mixed:
        text = text.lower()
    elif rng.random() < 0.18:
        text = text.lower()
    if rng.random() < 0.30:
        text = strip_accents(text)
    if rng.random() < 0.22:
        text = add_typo(rng, text)
    return text


def compose(
    rng: random.Random,
    core: str,
    urgence: str,
    sentiment: str,
    mixed: bool,
) -> tuple[str, str, str]:
    """Assemble un message et met les étiquettes en cohérence avec son contenu."""
    greetings = GREETINGS_DARIJA if mixed else GREETINGS_FR
    urg_elevee = URG_ELEVEE_MIX if mixed else URG_ELEVEE_FR
    urg_moyenne = URG_MOYENNE_FR
    neg_markers = NEG_MARKERS_MIX if mixed else NEG_MARKERS_FR
    pos_markers = POS_MARKERS_MIX if mixed else POS_MARKERS_FR

    parts: list[str] = []
    greeting = rng.choice(greetings)
    # Pas de salutation ajoutée si le message en contient déjà une.
    already_greeted = core.split(maxsplit=1)[0].strip(",").lower() in {
        "salam",
        "bsr",
        "slt",
        "bonjour",
        "bonsoir",
        "salut",
        "madame",
        "3afak",
    }
    if greeting and not already_greeted and rng.random() < 0.75:
        parts.append(greeting)
    parts.append(core)

    if rng.random() < 0.18 and urgence != "elevee":
        parts.append(rng.choice(urg_elevee))
        urgence = "elevee"
    elif rng.random() < 0.12 and urgence == "faible":
        parts.append(rng.choice(urg_moyenne))
        urgence = "moyenne"

    tone = rng.random()
    if tone < 0.16 and sentiment != "negatif":
        parts.append(rng.choice(neg_markers))
        sentiment = "negatif"
    elif tone < 0.44 and sentiment == "neutre" and urgence == "faible":
        # Ton chaleureux réservé aux demandes calmes, pour rester cohérent
        # avec le guide d'annotation (une critique reste négative).
        parts.append(rng.choice(pos_markers))
        sentiment = "positif"

    if mixed and rng.random() < 0.35:
        parts.append(rng.choice(MIX_TAILS))

    text = " ".join(part for part in parts if part)
    if not mixed and text and rng.random() < 0.85:
        text = text[0].upper() + text[1:]
    return text, urgence, sentiment


def make_message(rng: random.Random, categorie: str, mixed: bool) -> tuple[str, str, str]:
    """Construit un message (texte, urgence, sentiment) pour une catégorie."""
    if mixed:
        if rng.random() < 0.65:
            item = rng.choice(MIXED_INTENTS[categorie])
            core = fill(rng, rng.choice(item["variants"]))
            text, urgence, sentiment = compose(
                rng, core, item["urgence"], item["sentiment"], mixed=True
            )
        else:
            # Corps français + clôture en darija (code-switching fréquent).
            pool = SHORT_INTENTS[categorie] if rng.random() < 0.20 else FRENCH_INTENTS[categorie]
            item = rng.choice(pool)
            core = fill(rng, rng.choice(item["variants"]))
            text, urgence, sentiment = compose(
                rng, core, item["urgence"], item["sentiment"], mixed=False
            )
            text = f"{text} {rng.choice(MIX_TAILS)}"
    else:
        pool = SHORT_INTENTS[categorie] if rng.random() < SHORT_SHARE else FRENCH_INTENTS[categorie]
        item = rng.choice(pool)
        core = fill(rng, rng.choice(item["variants"]))
        text, urgence, sentiment = compose(
            rng, core, item["urgence"], item["sentiment"], mixed=False
        )

    text = normalize(degrade(rng, text, mixed))
    return text, urgence, sentiment


# ---------------------------------------------------------------------------
# Génération, nettoyage et découpage
# ---------------------------------------------------------------------------


def build_corpus() -> tuple[pd.DataFrame, int]:
    """Génère exactement 500 messages uniques selon la distribution cible."""
    rng = random.Random(SEED)
    rows: list[dict] = []
    seen: set[str] = set()
    mixed_count = 0

    for categorie, target in TARGET_DISTRIBUTION.items():
        mixed_target = round(target * MIXED_SHARE)
        produced = 0
        attempts = 0
        while produced < target:
            attempts += 1
            if attempts > 20_000:
                raise RuntimeError(f"Impossible de générer {target} messages pour {categorie}")
            mixed = produced < mixed_target
            text, urgence, sentiment = make_message(rng, categorie, mixed)
            key = text.casefold()
            if not text or key in seen:
                continue  # doublon exact : on regénère
            seen.add(key)
            rows.append(
                {
                    "texte": text,
                    "categorie": categorie,
                    "urgence": urgence,
                    "sentiment": sentiment,
                    "_mixed": mixed,
                }
            )
            produced += 1
            mixed_count += int(mixed)

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df.insert(0, "id", [f"MSG_{i:04d}" for i in range(1, len(df) + 1)])
    return df, mixed_count


def save_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Découpe 70/15/15, stratifié sur la catégorie (graine 42)."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["categorie"],
        random_state=SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["categorie"],
        random_state=SEED,
    )
    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, split in splits.items():
        split.to_csv(PROCESSED_DIR / f"{name}.csv", index=False, encoding="utf-8")
    return splits


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df, mixed_count = build_corpus()
    df_clean = df.drop(columns=["_mixed"]).drop_duplicates(subset=["texte"]).reset_index(drop=True)
    df_clean = df_clean[["id", "texte", "categorie", "urgence", "sentiment"]]

    assert len(df_clean) == N_MESSAGES, f"Corpus incomplet : {len(df_clean)} lignes"
    assert not df_clean["texte"].duplicated().any(), "Doublons restants"
    assert not df_clean.isna().any().any(), "Valeurs nulles détectées"
    assert df_clean["categorie"].value_counts().to_dict() == TARGET_DISTRIBUTION

    df_clean.to_csv(RAW_DIR / "dataset.csv", index=False, encoding="utf-8")
    splits = save_splits(df_clean)

    # Contrôles de taille après découpage
    assert len(splits["train"]) == 350, len(splits["train"])
    assert len(splits["val"]) == 75, len(splits["val"])
    assert len(splits["test"]) == 75, len(splits["test"])

    lengths = df_clean["texte"].str.len()
    words = df_clean["texte"].str.split().str.len()

    print("=== Corpus généré ===")
    print(f"Messages           : {len(df_clean)}")
    print(f"Doublons exacts    : {df_clean['texte'].duplicated().sum()}")
    print(f"Valeurs nulles     : {int(df_clean.isna().sum().sum())}")
    print(f"Messages mélangés  : {mixed_count} ({mixed_count / len(df_clean):.1%})")
    print(f"Messages < 40 car. : {(lengths < 40).sum()} ({(lengths < 40).mean():.1%})")
    print(f"Longueur (car.)    : min={lengths.min()} médiane={lengths.median():.0f} max={lengths.max()}")
    print(f"Longueur (mots)    : min={words.min()} médiane={words.median():.0f} max={words.max()}")
    print("\n--- Catégories ---")
    print(df_clean["categorie"].value_counts())
    print("\n--- Urgences ---")
    print(df_clean["urgence"].value_counts())
    print("\n--- Sentiments ---")
    print(df_clean["sentiment"].value_counts())
    print("\n--- Splits ---")
    for name, split in splits.items():
        print(f"{name:5s}: {len(split):3d} lignes")
        print(split["categorie"].value_counts().to_dict())
    print(f"\nFichiers écrits : {RAW_DIR / 'dataset.csv'}, {PROCESSED_DIR}/train|val|test.csv")


if __name__ == "__main__":
    main()
