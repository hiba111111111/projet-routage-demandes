# Routage automatique de demandes étudiantes (EMSI)

Objectif : classer automatiquement les demandes étudiantes reçues (catégorie, urgence, sentiment) afin de les router vers le service compétent.
Le projet s'appuie sur un corpus annoté de 500 messages en français (avec darija/arabizi ponctuel) et une démarche NLP supervisée.
La sortie alimente une API FastAPI et une interface Gradio, avec un enchaînement d'automatisation dans n8n.

## Approches comparées

1. **Baseline classique** : TF-IDF + scikit-learn.
2. **Modèle pré-entraîné français** : fine-tuning de `camembert-base`.
3. **Comparaison des deux** : mêmes métriques, même split, choix argumenté.

## Arborescence

```
.
├── README.md
├── .gitignore
├── requirements.txt
├── docs/
│   └── 01_cadrage.md
├── data/
│   ├── raw/            # messages bruts
│   └── processed/      # données nettoyées / annotées
├── notebooks/          # exploration et expérimentations
├── src/                # code Python du projet
│   └── __init__.py
├── api/                # service FastAPI
├── models/             # modèles entraînés
└── figures/            # graphiques et résultats
```

Le cadrage détaillé (catégories, routage, urgence, sentiment, corpus, règles d'arbitrage) est dans `docs/01_cadrage.md`.

## Environnement (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
