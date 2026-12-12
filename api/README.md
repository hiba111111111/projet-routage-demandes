# API de routage des demandes EMSI

Service FastAPI qui expose le modèle CamemBERT fine-tuné du projet. Il classe un
message étudiant sur trois axes : **catégorie** (prédite par le modèle),
**urgence** et **sentiment** (heuristiques lexicales), avec un score de confiance.

| Endpoint | Méthode | Rôle |
| --- | --- | --- |
| `/health` | GET | Statut du service et modèle réellement chargé |
| `/classify` | POST | Classification d'un message |
| `/docs` | GET | Interface Swagger interactive |

## Installation

Depuis la racine du projet, avec l'environnement virtuel déjà créé :

```bash
.venv/Scripts/python -m pip install -r api/requirements.txt
```

Sous Linux / macOS : `python -m pip install -r api/requirements.txt`.

## Lancement

Toujours depuis la racine du projet (le modèle est cherché dans
`models/camembert/`) :

```bash
.venv/Scripts/python -m uvicorn api.main:app --port 8001 --reload
```

Le service écoute sur <http://127.0.0.1:8001>. Les options utiles :

- `--reload` : recharge le code à chaque modification (développement) ;
- `--host 0.0.0.0 --port 8080` : écoute sur toutes les interfaces, autre port ;
- sans `--reload` pour une exécution stable pendant une démonstration.

Au démarrage, le journal indique le modèle chargé et le périphérique :

```
[API] Modèle chargé : camembert-base fine-tuné (camembert) (cpu)
INFO:     Uvicorn running on http://127.0.0.1:8001
```

Le premier chargement prend quelques secondes (environ 440 Mo de poids). Si
`models/camembert/` est absent, l'API **démarre quand même** avec un classifieur
lexical de secours : `/health` renvoie alors `"statut": "degrade"` et le champ
`avertissement` explique pourquoi. Pour tester ce repli volontairement :

```bash
EMSI_MODEL_DIR=models/inexistant .venv/Scripts/python -m uvicorn api.main:app --port 8001
```

## Tester via Swagger (`/docs`)

1. Lancer le service, puis ouvrir <http://127.0.0.1:8001/docs>.
2. Déplier `GET /health` → **Try it out** → **Execute** : la réponse doit contenir
   `"statut": "ok"` et `"mode": "camembert"`.
3. Déplier `POST /classify` → **Try it out** : le corps de requête est prérempli.
4. Remplacer `texte` par un message, puis **Execute**.

Exemple de requête :

```json
{ "texte": "bonjour, je n'arrive pas à me connecter au wifi de l'école, c'est urgent" }
```

Réponse :

```json
{
  "categorie": "technique",
  "urgence": "elevee",
  "sentiment": "neutre",
  "confiance": 0.7203,
  "modele_utilise": "camembert-base fine-tuné (camembert)"
}
```

Le schéma complet est aussi disponible en JSON sur
<http://127.0.0.1:8001/openapi.json>.

### En ligne de commande

```bash
curl -X POST http://127.0.0.1:8001/classify \
  -H "Content-Type: application/json" \
  -d '{"texte": "salam, bghit echeancier dyal frais, 3afak bzerba"}'
```

```bash
curl http://127.0.0.1:8001/health
```

## Champs de la réponse

| Champ | Valeurs | Origine |
| --- | --- | --- |
| `categorie` | `administratif`, `pedagogique`, `technique`, `financier`, `autre` | CamemBERT |
| `urgence` | `faible`, `moyenne`, `elevee` | heuristique |
| `sentiment` | `positif`, `neutre`, `negatif` | heuristique |
| `confiance` | 0 à 1 | probabilité softmax du modèle |
| `modele_utilise` | texte libre | modèle réellement employé |

Un score de confiance bas signale un message ambigu : c'est le cas typique de la
classe `autre`, la plus difficile du projet (F1 0,600 en partie 4). Ces messages
gagnent à être triés par un opérateur plutôt que routés automatiquement.
