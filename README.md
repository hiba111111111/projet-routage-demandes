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
├── requirements.txt
├── app.py                  # interface Gradio -> webhook n8n
├── docs/
│   ├── 01_cadrage.md
│   ├── 02_guide_annotation.md
│   ├── prompts.md          # prompts LLM et validation Pydantic
│   └── workflow_n8n.md     # workflow d'automatisation
├── data/
│   ├── raw/                # corpus complet (dataset.csv)
│   └── processed/          # train / val / test (70/15/15)
├── notebooks/              # 01 données, 02 baseline, 03 CamemBERT, 04 LLM, 05 comparaison
├── src/
│   ├── generate_dataset.py # corpus synthétique de 500 messages
│   ├── baseline_models.py  # TF-IDF + LogisticRegression / LinearSVC
│   ├── train_camembert.py  # fine-tuning camembert-base
│   ├── evaluate_llm.py     # LLM en prompting (zero-shot / few-shot)
│   └── comparer_approches.py
├── api/                    # service FastAPI (/health, /classify)
├── n8n/workflow.json       # workflow de routage à importer dans n8n
├── models/camembert/       # modèle fine-tuné (non versionné)
├── reports/                # métriques, rapports, prédictions
└── figures/                # graphiques et matrices de confusion
```

Le cadrage détaillé (catégories, routage, urgence, sentiment, corpus, règles d'arbitrage) est dans `docs/01_cadrage.md`.

## Environnement (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproduire les résultats

```powershell
python src/generate_dataset.py     # corpus + splits
python src/baseline_models.py      # partie 3
python src/train_camembert.py      # partie 4 (~20 min sur CPU)
python src/evaluate_llm.py         # partie 5 (simulation sans clé API)
python src/comparer_approches.py   # partie 6
```

## Démonstration de bout en bout

1. API : `python -m uvicorn api.main:app --port 8001` (voir `api/README.md`).
2. n8n : importer `n8n/workflow.json` (voir `docs/workflow_n8n.md`), configurer
   les identifiants SMTP et Google Sheets, puis **Save** et **Publish** pour
   activer le workflow.
3. Interface : `python app.py`, puis ouvrir <http://127.0.0.1:7860>. L'interface
   appelle l'URL de production `/webhook/routage-em`, active en continu : aucun
   clic n'est nécessaire dans n8n entre deux envois. Pour suivre une exécution
   nœud par nœud, utiliser le mode test :
   `EMSI_WEBHOOK_URL=http://localhost:5678/webhook-test/routage-em` et cliquer sur
   **Execute workflow** avant chaque envoi.
