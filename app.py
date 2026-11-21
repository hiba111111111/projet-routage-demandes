"""Interface Gradio de démonstration du routage des demandes étudiantes EMSI.

L'interface ne classe rien elle-même : elle transmet le message au webhook n8n,
qui appelle l'API FastAPI `/classify`, décide du routage, notifie le service
compétent et journalise la demande. L'écran affiche la décision réelle renvoyée
par le workflow :

- `statut = "route"` : référence, catégorie, confiance, urgence et priorité ;
- `statut = "en_attente_validation"` : la demande est acceptée mais mise en file
  de validation humaine, avec le motif.

Lancement (depuis la racine du projet, dans l'environnement virtuel) :
    python app.py
Puis ouvrir http://127.0.0.1:7860

Prérequis : n8n lancé sur http://localhost:5678 et workflow publié (actif).
L'interface appelle par défaut l'URL de production `/webhook/routage-em`, qui
écoute en permanence : aucun clic n'est nécessaire dans n8n entre deux envois.

Pour déboguer en mode test (exécution visible nœud par nœud sur le canevas),
pointer `EMSI_WEBHOOK_URL` vers `http://localhost:5678/webhook-test/routage-em`
et cliquer sur « Execute workflow » dans n8n avant chaque envoi.
"""

from __future__ import annotations

import json
import os

import gradio as gr
import requests

# URL de production par défaut : disponible en continu une fois le workflow
# publié. Le mode test (`/webhook-test/...`) reste accessible via la variable.
WEBHOOK_URL = os.environ.get(
    "EMSI_WEBHOOK_URL", "http://localhost:5678/webhook/routage-em"
)
MODE_TEST = "/webhook-test/" in WEBHOOK_URL

# Le workflow retente l'appel à l'API une fois (2 s d'attente) avec un timeout de
# 15 s par tentative : la réponse peut donc arriver tardivement. Un timeout trop
# court côté interface afficherait une erreur alors que le routage a eu lieu.
DELAI_MAX = 60

# Motifs écrits par le nœud « File de validation humaine » du workflow n8n.
EXPLICATIONS_MOTIF = {
    "api_indisponible_timeout_ou_erreur_http": (
        "l'API de classification n'a pas répondu (service arrêté, timeout ou erreur HTTP)"
    ),
    "confiance_insuffisante": "confiance du modèle inférieure au seuil de 0,70",
    "reponse_invalide": "réponse de l'API hors contrat (catégorie ou confiance invalide)",
}


def _ligne(libelle: str, valeur: object) -> str:
    """Une ligne de la fiche de résultat, au format Markdown."""
    return f"- **{libelle} :** {valeur}"


def router_demande(texte_demande: str, expediteur: str) -> str:
    """Envoie la demande au webhook n8n et met en forme la décision reçue."""
    texte = (texte_demande or "").strip()
    if not texte:
        return "⚠️ Veuillez saisir une demande avant d'envoyer."

    payload = {"message": texte, "email": (expediteur or "").strip() or "anonyme"}

    try:
        response = requests.post(WEBHOOK_URL, json=payload, timeout=DELAI_MAX)
    except requests.exceptions.Timeout:
        return "\n".join(
            [
                f"❌ **Aucune réponse du webhook après {DELAI_MAX} s.**",
                "",
                _ligne("URL appelée", f"`{WEBHOOK_URL}`"),
                "",
                "Le workflow a peut-être continué son traitement : vérifier "
                "l'historique des exécutions dans n8n avant de renvoyer la demande.",
            ]
        )
    except requests.exceptions.ConnectionError:
        return "\n".join(
            [
                "❌ **Connexion au webhook impossible.**",
                "",
                _ligne("URL appelée", f"`{WEBHOOK_URL}`"),
                "",
                "1. Vérifier que n8n tourne (`http://localhost:5678`, conteneur "
                "Docker `n8n` démarré).",
                "2. Vérifier l'URL via la variable d'environnement "
                "`EMSI_WEBHOOK_URL` si n8n écoute sur un autre port.",
            ]
        )

    if response.status_code == 404:
        if MODE_TEST:
            conseil = (
                "En mode test, l'URL n'accepte qu'un envoi par écoute : cliquer sur "
                "**Execute workflow** dans n8n puis renvoyer la demande."
            )
        else:
            conseil = (
                "Le workflow n'est pas publié : dans n8n, cliquer sur **Save** puis "
                "**Publish** pour l'activer, puis renvoyer la demande."
            )
        return "\n".join(
            [
                "⚠️ **Webhook introuvable (HTTP 404).**",
                "",
                _ligne("URL appelée", f"`{WEBHOOK_URL}`"),
                "",
                conseil,
            ]
        )

    if response.status_code != 200:
        return f"⚠️ Erreur n8n (HTTP {response.status_code}) :\n\n```\n{response.text[:1000]}\n```"

    try:
        data = response.json()
    except ValueError:
        return (
            "⚠️ **Réponse non JSON renvoyée par n8n.**\n\n"
            f"```\n{response.text[:1000]}\n```"
        )

    statut = data.get("statut")

    if statut == "route":
        confiance = data.get("confiance")
        try:
            confiance_affichee = f"{float(confiance):.2f}"
        except (TypeError, ValueError):
            confiance_affichee = "N/A"
        return "\n".join(
            [
                "✅ **Demande routée automatiquement.**",
                "",
                _ligne("Référence", data.get("reference", "N/A")),
                _ligne("Service destinataire", data.get("categorie", "N/A")),
                _ligne("Confiance", confiance_affichee),
                _ligne("Urgence", data.get("urgence", "N/A")),
                _ligne("Priorité", data.get("priorite", "N/A")),
                "",
                "Le service compétent a été notifié et la demande est enregistrée "
                "dans l'historique.",
            ]
        )

    if statut == "en_attente_validation":
        motif = data.get("motif")
        return "\n".join(
            [
                "⏳ **Demande mise en file de validation humaine.**",
                "",
                _ligne(
                    "Motif",
                    EXPLICATIONS_MOTIF.get(motif, motif or "motif non précisé"),
                ),
                "",
                "Aucun routage automatique n'a été effectué : la demande est "
                "enregistrée dans la feuille « Validation humaine » et sera traitée "
                "manuellement.",
            ]
        )

    # Statut absent ou inconnu : on montre la réponse brute plutôt que de
    # deviner ce que le workflow a fait.
    return "\n".join(
        [
            "⚠️ **Réponse inattendue du webhook.**",
            "",
            "```json",
            json.dumps(data, ensure_ascii=False, indent=2),
            "```",
        ]
    )


demo = gr.Interface(
    fn=router_demande,
    inputs=[
        gr.Textbox(
            lines=4,
            placeholder=(
                "Ex : Bonjour, je n'arrive pas à régler mes frais de scolarité, "
                "c'est urgent."
            ),
            label="Demande de l'étudiant",
        ),
        gr.Textbox(
            lines=1,
            placeholder="etudiant@emsi.ma",
            label="E-mail de l'étudiant (optionnel)",
        ),
    ],
    outputs=gr.Markdown(label="Décision du routage"),
    title="EMSI - Routage automatique des demandes étudiantes",
    description=(
        "La demande est envoyée au webhook n8n, classée par l'API FastAPI "
        "(catégorie, urgence, sentiment), puis routée vers le service compétent. "
        "En dessous du seuil de confiance de 0,70, elle part en validation humaine."
    ),
    examples=[
        [
            "Bonjour, je n'arrive pas à me connecter au wifi de l'école, c'est urgent.",
            "etudiant@emsi.ma",
        ],
        [
            "salam, bghit echeancier dyal frais, 3afak bzerba",
            "etudiant@emsi.ma",
        ],
        [
            "merci beaucoup pour votre aide, bonne continuation",
            "",
        ],
    ],
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
