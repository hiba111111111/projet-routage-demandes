"""Interface Gradio de démonstration du routage des demandes étudiantes EMSI.

L'interface ne classe rien elle-même : elle transmet le message au webhook n8n,
qui appelle l'API FastAPI `/classify`, décide du routage, notifie le service
compétent et journalise la demande. L'écran affiche la décision réelle renvoyée
par le workflow, sous forme de carte :

- `statut = "route"` : carte verte avec le service destinataire, la jauge de
  confiance (et le seuil 0,70), le badge de priorité, l'urgence et la référence ;
- `statut = "en_attente_validation"` : carte orange, la demande est acceptée
  mais mise en file de validation humaine, avec le motif.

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

import html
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

# Seuil appliqué par le nœud n8n « Confiance suffisante (0,70) ? ».
SEUIL_CONFIANCE = 0.70

# Motifs écrits par le nœud « File de validation humaine » du workflow n8n.
EXPLICATIONS_MOTIF = {
    "api_indisponible_timeout_ou_erreur_http": (
        "l'API de classification n'a pas répondu (service arrêté, timeout ou erreur HTTP)"
    ),
    "confiance_insuffisante": "confiance du modèle inférieure au seuil de 0,70",
    "reponse_invalide": "réponse de l'API hors contrat (catégorie ou confiance invalide)",
}

# Service notifié pour chaque catégorie (cf. nœuds « Notifier … » du workflow) :
# icône, nom du service, libellé de la catégorie.
SERVICES = {
    "administratif": ("🏫", "Scolarité", "administratif"),
    "pedagogique": ("📚", "Service pédagogique", "pédagogique"),
    "technique": ("💻", "Support informatique", "technique"),
    "financier": ("💳", "Service financier", "financier"),
    "autre": ("🧭", "Accueil / orientation", "autre"),
}

# Priorité calculée par n8n à partir de l'urgence : couleur du badge, libellé.
PRIORITES = {
    "P1": ("#dc2626", "P1 · à traiter en premier"),
    "P2": ("#ea580c", "P2 · à traiter rapidement"),
    "P3": ("#64748b", "P3 · traitement normal"),
}

URGENCES = {"elevee": "élevée", "moyenne": "moyenne", "faible": "faible"}

# Les cartes ont leurs propres couleurs de fond et de texte : elles restent
# lisibles avec le thème clair comme avec le thème sombre de Gradio.
CSS = """
.emsi-carte { border-radius: 14px; padding: 18px 20px; border: 1px solid;
  line-height: 1.45; }
.emsi-carte.ok { background: #ecfdf5; border-color: #10b981; color: #064e3b; }
.emsi-carte.attente { background: #fff7ed; border-color: #f59e0b; color: #78350f; }
.emsi-carte.erreur { background: #fef2f2; border-color: #ef4444; color: #7f1d1d; }
.emsi-titre { font-size: 1.15rem; font-weight: 700; margin: 0 0 12px; }
.emsi-service { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }
.emsi-service .icone { font-size: 2rem; }
.emsi-service .nom { font-size: 1.1rem; font-weight: 700; }
.emsi-service .cat { font-size: .85rem; opacity: .8; }
.emsi-grille { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px; margin-top: 10px; }
.emsi-case { background: rgba(255, 255, 255, .75); border-radius: 10px; padding: 8px 10px; }
.emsi-case .lib { font-size: .72rem; text-transform: uppercase; letter-spacing: .04em;
  opacity: .7; }
.emsi-case .val { font-weight: 700; margin-top: 2px; }
.emsi-badge { display: inline-block; color: #fff; border-radius: 999px;
  padding: 2px 10px; font-size: .85rem; }
.emsi-jauge { position: relative; height: 12px; border-radius: 999px;
  background: rgba(0, 0, 0, .12); margin: 8px 0 4px; }
.emsi-jauge .rempli { height: 100%; border-radius: 999px; }
.emsi-jauge .seuil { position: absolute; top: -4px; bottom: -4px; width: 2px;
  background: #111827; }
.emsi-legende { display: flex; justify-content: space-between; font-size: .75rem;
  opacity: .8; }
.emsi-note { font-size: .9rem; margin-top: 12px; }
.emsi-carte code, .emsi-carte pre { background: rgba(0, 0, 0, .07); border-radius: 6px;
  padding: 1px 5px; color: inherit; }
.emsi-carte pre { padding: 10px; white-space: pre-wrap; overflow-x: auto; }
"""


def _e(valeur: object) -> str:
    """Échappe une valeur avant de l'insérer dans le HTML."""
    return html.escape(str(valeur))


def _carte(classe: str, titre: str, corps: str) -> str:
    """Encadré coloré : `ok` (vert), `attente` (orange) ou `erreur` (rouge)."""
    return (
        f'<div class="emsi-carte {classe}">'
        f'<div class="emsi-titre">{titre}</div>{corps}</div>'
    )


def _case(libelle: str, valeur_html: str) -> str:
    """Une case libellé / valeur ; `valeur_html` doit déjà être échappée."""
    return (
        f'<div class="emsi-case"><div class="lib">{_e(libelle)}</div>'
        f'<div class="val">{valeur_html}</div></div>'
    )


def _jauge_confiance(confiance: float) -> str:
    """Barre de confiance avec le repère du seuil de routage automatique."""
    largeur = max(0.0, min(1.0, confiance)) * 100
    couleur = "#10b981" if confiance >= SEUIL_CONFIANCE else "#f59e0b"
    seuil = SEUIL_CONFIANCE * 100
    return (
        '<div class="emsi-case"><div class="lib">Confiance du modèle</div>'
        f'<div class="val">{confiance:.2f}</div>'
        '<div class="emsi-jauge">'
        f'<div class="rempli" style="width:{largeur:.0f}%;background:{couleur}"></div>'
        f'<div class="seuil" style="left:{seuil:.0f}%"></div></div>'
        '<div class="emsi-legende"><span>0</span>'
        f"<span>seuil {SEUIL_CONFIANCE:.2f}</span><span>1</span></div></div>"
    )


def _erreur(titre: str, details_html: str, avec_url: bool = True) -> str:
    """Carte rouge : problème technique entre l'interface et n8n."""
    corps = ""
    if avec_url:
        corps += f"<div>URL appelée : <code>{_e(WEBHOOK_URL)}</code></div>"
    corps += f'<div class="emsi-note">{details_html}</div>'
    return _carte("erreur", f"❌ {_e(titre)}", corps)


def carte_routee(data: dict) -> str:
    """Carte verte : demande routée automatiquement vers un service."""
    categorie = str(data.get("categorie", "")).lower()
    icone, service, libelle_cat = SERVICES.get(
        categorie, ("📨", categorie or "N/A", categorie or "N/A")
    )

    priorite = str(data.get("priorite", ""))
    couleur, libelle_prio = PRIORITES.get(priorite, ("#64748b", priorite or "N/A"))
    badge = (
        f'<span class="emsi-badge" style="background:{couleur}">{_e(libelle_prio)}</span>'
    )

    urgence = data.get("urgence", "N/A")
    urgence = URGENCES.get(str(urgence), urgence)
    reference = f"<code>{_e(data.get('reference', 'N/A'))}</code>"

    try:
        jauge = _jauge_confiance(float(data.get("confiance")))
    except (TypeError, ValueError):
        jauge = _case("Confiance du modèle", "N/A")

    corps = (
        '<div class="emsi-service">'
        f'<span class="icone">{icone}</span><div>'
        f'<div class="nom">{_e(service)}</div>'
        f'<div class="cat">catégorie : {_e(libelle_cat)}</div></div></div>'
        f"{jauge}"
        '<div class="emsi-grille">'
        f'{_case("Priorité", badge)}'
        f'{_case("Urgence", _e(urgence))}'
        f'{_case("Référence", reference)}'
        "</div>"
        '<div class="emsi-note">📧 Le service a été notifié par e-mail et la demande '
        "est enregistrée dans l'historique.</div>"
    )
    return _carte("ok", "✅ Demande routée automatiquement", corps)


def carte_attente(data: dict) -> str:
    """Carte orange : demande mise en file de validation humaine."""
    motif = data.get("motif")
    explication = EXPLICATIONS_MOTIF.get(motif, motif or "motif non précisé")
    corps = (
        '<div class="emsi-service"><span class="icone">👤</span><div>'
        '<div class="nom">Validation humaine</div>'
        '<div class="cat">aucun service notifié automatiquement</div></div></div>'
        f'<div class="emsi-grille">{_case("Motif", _e(explication))}</div>'
        '<div class="emsi-note">La demande est enregistrée dans la feuille '
        "« Validation humaine » et sera traitée manuellement par un agent.</div>"
    )
    return _carte("attente", "⏳ Demande mise en file de validation humaine", corps)


def router_demande(texte_demande: str, expediteur: str) -> str:
    """Envoie la demande au webhook n8n et met en forme la décision reçue."""
    texte = (texte_demande or "").strip()
    if not texte:
        return _carte(
            "attente", "⚠️ Demande vide", "Veuillez saisir une demande avant d'envoyer."
        )

    payload = {"message": texte, "email": (expediteur or "").strip() or "anonyme"}

    try:
        response = requests.post(WEBHOOK_URL, json=payload, timeout=DELAI_MAX)
    except requests.exceptions.Timeout:
        return _erreur(
            f"Aucune réponse du webhook après {DELAI_MAX} s",
            "Le workflow a peut-être continué son traitement : vérifier l'onglet "
            "<b>Executions</b> dans n8n avant de renvoyer la demande.",
        )
    except requests.exceptions.ConnectionError:
        return _erreur(
            "Connexion au webhook impossible",
            "Vérifier que n8n tourne (<code>http://localhost:5678</code>, conteneur "
            "Docker <code>n8n</code> démarré), ou corriger l'URL via la variable "
            "d'environnement <code>EMSI_WEBHOOK_URL</code>.",
        )

    if response.status_code == 404:
        if MODE_TEST:
            conseil = (
                "En mode test, l'URL n'accepte qu'un envoi par écoute : cliquer sur "
                "<b>Execute workflow</b> dans n8n puis renvoyer la demande."
            )
        else:
            conseil = (
                "Le workflow n'est pas publié : dans n8n, cliquer sur <b>Save</b> "
                "puis <b>Publish</b> pour l'activer, puis renvoyer la demande."
            )
        return _erreur("Webhook introuvable (HTTP 404)", conseil)

    if response.status_code != 200:
        return _erreur(
            f"Erreur n8n (HTTP {response.status_code})",
            f"<pre>{_e(response.text[:1000])}</pre>",
            avec_url=False,
        )

    try:
        data = response.json()
    except ValueError:
        return _erreur(
            "Réponse non JSON renvoyée par n8n",
            f"<pre>{_e(response.text[:1000])}</pre>",
            avec_url=False,
        )

    statut = data.get("statut")
    if statut == "route":
        return carte_routee(data)
    if statut == "en_attente_validation":
        return carte_attente(data)

    # Statut absent ou inconnu : on montre la réponse brute plutôt que de
    # deviner ce que le workflow a fait.
    return _erreur(
        "Réponse inattendue du webhook",
        f"<pre>{_e(json.dumps(data, ensure_ascii=False, indent=2))}</pre>",
        avec_url=False,
    )


# ---------------------------------------------------------------------------
# Mise en page : bandeau, formulaire à gauche, décision à droite
# ---------------------------------------------------------------------------

# Exemples vérifiés sur l'API (catégorie et confiance attendues dans le libellé).
EXEMPLES = [
    ("💻 P1 · wifi urgent",
     "Bonjour, je n'arrive pas à me connecter au wifi de l'école, c'est urgent."),
    ("💻 P1 · ordinateur bloqué",
     "Mon ordinateur portable est bloqué sur l'écran de démarrage et je dois "
     "rendre mon projet demain."),
    ("🏫 P1 · darija",
     "salam, bghit attestation dyal scolarite daba, 3afak"),
    ("🏫 P2 · attestation",
     "Bonjour, je souhaite obtenir une attestation de scolarité svp, j'en ai "
     "besoin rapidement."),
    ("📚 P3 · rattrapages",
     "Je n'ai pas compris le cours, le professeur peut-il refaire la séance ? "
     "quand sont les rattrapages ?"),
    ("👤 validation · paiement",
     "Bonjour, je voudrais payer mes frais de scolarité en plusieurs fois, "
     "est-ce possible d'avoir un échéancier ?"),
    ("👤 validation · remerciement",
     "merci beaucoup pour votre aide, bonne continuation"),
]

CARTE_VIDE = _carte(
    "vide",
    "📭 En attente d'une demande",
    "Saisissez une demande à gauche ou choisissez un exemple, puis cliquez sur "
    "<b>Envoyer</b>. La décision du workflow s'affichera ici.",
)

BANDEAU = f"""
<div class="emsi-bandeau">
  <div class="emsi-bandeau-titre">🎓 EMSI · Routage automatique des demandes étudiantes</div>
  <div class="emsi-bandeau-sous">Webhook n8n → API de classification (CamemBERT) →
    service compétent · seuil de confiance {SEUIL_CONFIANCE:.2f}, en dessous :
    validation humaine</div>
  <div class="emsi-etapes">
    <span>📝 Demande</span><span>→</span><span>🤖 Classification</span><span>→</span>
    <span>🔀 Aiguillage</span><span>→</span><span>📧 Service notifié</span>
  </div>
</div>
"""

CSS_PAGE = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
.emsi-bandeau { background: linear-gradient(120deg, #0f3d75, #1d6fb8);
  color: #fff; border-radius: 16px; padding: 22px 26px; margin-bottom: 6px; }
.emsi-bandeau, .emsi-bandeau * { color: #fff !important; }
.emsi-bandeau-titre { font-size: 1.45rem; font-weight: 800; }
.emsi-bandeau-sous { opacity: .9; margin-top: 4px; font-size: .95rem; }
.emsi-etapes { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px;
  font-size: .85rem; }
.emsi-etapes span:nth-child(odd) { background: rgba(255, 255, 255, .16);
  border-radius: 999px; padding: 3px 12px; }
.emsi-etapes span:nth-child(even) { opacity: .7; padding-top: 3px; }
.emsi-panneau { background: #fff; border: 1px solid #e2e8f0; border-radius: 16px;
  padding: 16px !important; box-shadow: 0 1px 3px rgba(15, 23, 42, .06); }
.emsi-sous-titre { font-weight: 700; color: #0f172a; font-size: 1.05rem; }
.emsi-exemple button { border-radius: 999px !important; font-size: .82rem !important; }
.emsi-carte.vide { background: #f8fafc; border-color: #cbd5e1; border-style: dashed;
  color: #334155; }
.emsi-pied { text-align: center; font-size: .8rem; color: #64748b; margin-top: 6px; }
.emsi-pied code { background: #f1f5f9; border-radius: 6px; padding: 1px 5px; }
"""

# La page est conçue en thème clair : on retire la classe `dark` que Gradio
# ajoute quand le navigateur est en mode sombre.
JS_THEME_CLAIR = "() => { document.body.classList.remove('dark'); }"

THEME = gr.themes.Soft(
    primary_hue="blue",
    neutral_hue="slate",
    radius_size="lg",
    # Polices système : la page reste identique hors connexion.
    font=["Segoe UI", "system-ui", "sans-serif"],
)


def effacer() -> tuple[str, str, str]:
    """Vide le formulaire et remet la carte d'attente."""
    return "", "", CARTE_VIDE


with gr.Blocks(title="EMSI · Routage des demandes") as demo:
    gr.HTML(BANDEAU)

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes="emsi-panneau"):
            gr.HTML('<div class="emsi-sous-titre">📝 Votre demande</div>')
            demande = gr.Textbox(
                lines=5,
                show_label=False,
                placeholder=(
                    "Ex : Bonjour, je n'arrive pas à régler mes frais de "
                    "scolarité, c'est urgent."
                ),
            )
            email = gr.Textbox(
                lines=1,
                label="✉️ E-mail de l'étudiant (optionnel)",
                placeholder="etudiant@emsi.ma",
            )
            with gr.Row():
                bouton_effacer = gr.Button("Effacer", variant="secondary")
                bouton_envoyer = gr.Button("Envoyer ▶", variant="primary")

            gr.HTML('<div class="emsi-sous-titre">💡 Exemples vérifiés</div>')
            with gr.Row(elem_classes="emsi-exemple"):
                for libelle, texte_exemple in EXEMPLES:
                    gr.Button(libelle, size="sm").click(
                        lambda t=texte_exemple: t, outputs=demande
                    )

        with gr.Column(scale=6, elem_classes="emsi-panneau"):
            gr.HTML('<div class="emsi-sous-titre">📊 Décision du routage</div>')
            resultat = gr.HTML(CARTE_VIDE)

    mode = "test (/webhook-test)" if MODE_TEST else "production"
    gr.HTML(
        f'<div class="emsi-pied">Webhook : <code>{_e(WEBHOOK_URL)}</code> · '
        f"mode {mode}</div>"
    )

    bouton_envoyer.click(router_demande, inputs=[demande, email], outputs=resultat)
    bouton_effacer.click(effacer, outputs=[demande, email, resultat])


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=THEME,
        css=CSS + CSS_PAGE,
        js=JS_THEME_CLAIR,
    )
