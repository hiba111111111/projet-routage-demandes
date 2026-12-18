# Tutoriel : routage automatique des demandes étudiantes avec CamemBERT, FastAPI et n8n

Ce tutoriel permet de reproduire l'automatisation complète, de l'installation jusqu'à la démonstration, sans aide extérieure. Comptez environ 1 h 30, dont 20 minutes d'entraînement du modèle.

---

## 1. Le problème

Une école reçoit chaque jour des messages d'étudiants dans une boîte partagée. Aujourd'hui, une personne lit chaque message, devine son sujet, juge son urgence et le transfère au bon service. Ce tri est lent et répétitif. Il est aussi difficile, car les messages mélangent français formel, SMS abrégés, fautes de frappe, darija et arabizi (« salam, bghit attestation… »).

**Objectif de l'automatisation :** classer chaque message et l'envoyer automatiquement au bon service, mais seulement quand le modèle est sûr de lui. Les cas douteux restent confiés à un humain. Aucune demande ne doit être perdue, et chaque décision doit être tracée.

| Catégorie | Service destinataire | Exemples |
|---|---|---|
| administratif | Scolarité | attestation, inscription, stage, PFE |
| pedagogique | Service pédagogique | cours, notes, examens, emploi du temps |
| technique | Informatique | wifi, mot de passe, plateforme, VPN |
| financier | Service financier | frais, paiement, échéancier, bourse |
| autre | Tri humain | message vague, remerciement, multi-services |

---

## 2. Vue d'ensemble de la solution

```
Étudiant → Interface Gradio (:7860) → Webhook n8n (:5678)
        → API FastAPI + CamemBERT (:8001) → catégorie + confiance
        → n8n : réponse valide ? confiance ≥ 0,70 ?
              oui → e-mail au service + ligne « Historique » (Google Sheets)
              non → ligne « Validation humaine » avec le motif
        → réponse affichée à l'étudiant (carte verte ou orange)
```

- **Le modèle** (CamemBERT fine-tuné) prédit la catégorie et une confiance. Des règles lexicales estiment l'urgence et le sentiment.
- **n8n** vérifie la réponse, applique le seuil de 0,70, choisit le service, envoie l'e-mail et écrit dans Google Sheets.
- **L'humain** traite la file « Validation humaine » : confiance trop basse, réponse invalide ou API en panne.

---

## 3. Outils utilisés

| Outil | Rôle |
|---|---|
| Python 3.12 | langage de tout le projet |
| pandas, scikit-learn | données, baseline TF-IDF + LinearSVC, métriques |
| PyTorch, Transformers | fine-tuning et inférence de CamemBERT (CPU) |
| Pydantic | validation des entrées et sorties (API et LLM) |
| FastAPI, Uvicorn | API REST qui expose le modèle |
| n8n (dans Docker Desktop) | orchestration du workflow de routage |
| Google Sheets | historique et file de validation humaine |
| SMTP | e-mails envoyés aux services |
| Gradio | interface web de démonstration |
| Jupyter | notebooks d'analyse (01 à 05) |

---

## 4. Prérequis

- Windows 10/11, Linux ou macOS, avec **8 Go de RAM** au minimum. Aucun GPU n'est nécessaire.
- **Python 3.12** installé, et accessible avec la commande `python`.
- **Docker Desktop** installé et démarré.
- **Git**, pour récupérer le projet.
- Un **compte Google**, pour Google Sheets et Google Cloud.
- Un **compte e-mail avec accès SMTP**. Avec Gmail, il faut un « mot de passe d'application », qui demande d'activer la validation en deux étapes.
- Environ **3 Go d'espace disque** : les dépendances et le modèle de 440 Mo.

---

## 5. Installation

### 5.1 Récupérer le projet

```powershell
git clone <url-du-depot> projet-routage-demandes
cd projet-routage-demandes
```

### 5.2 Créer l'environnement Python

Sous Windows (PowerShell) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Sous Linux ou macOS :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

L'invite du terminal doit maintenant commencer par `(.venv)`.

---

## 6. Données d'entrée (input)

### 6.1 Générer le corpus

```powershell
python src/generate_dataset.py
```

Le script crée un corpus **synthétique** de 500 messages annotés, puis le découpe en trois fichiers. Le découpage est stratifié (même proportion de chaque classe partout) et utilise la graine 42 :

- `data/processed/train.csv` : 350 messages, pour l'entraînement ;
- `data/processed/val.csv` : 75 messages, pour les réglages ;
- `data/processed/test.csv` : 75 messages, pour l'évaluation finale.

Chaque ligne contient `id`, `texte`, `categorie`, `urgence` et `sentiment`. Les noms et matricules sont remplacés par `[NOM]` et `[MATRICULE]`.

Répartition des catégories : 145 administratif, 130 pédagogique, 110 technique, 75 financier, 40 autre. Environ 27 % des messages contiennent de la darija ou de l'arabizi.

### 6.2 Format de l'entrée en production

Le webhook n8n attend un JSON de cette forme :

```json
{ "message": "bonjour, je n'arrive pas à me connecter au wifi de l'école, c'est urgent",
  "email": "etudiant@exemple.ma" }
```

L'API reçoit ensuite le texte seul : `{ "texte": "..." }`, de 1 à 5 000 caractères.

---

## 7. Entraîner et comparer les modèles

Lancez ces commandes dans l'ordre :

```powershell
python src/baseline_models.py      # TF-IDF + LinearSVC / LogisticRegression (< 1 s)
python src/train_camembert.py      # fine-tuning de CamemBERT (~20 min sur CPU)
python src/evaluate_llm.py         # LLM zero-shot et few-shot (simulation sans clé)
python src/comparer_approches.py   # comparaison des trois approches
```

Résultats attendus sur le jeu de test (75 messages). De petites variations sont possibles selon la machine.

| Approche | Accuracy | F1-macro |
|---|---|---|
| TF-IDF + LinearSVC | 0,893 | 0,791 |
| **CamemBERT fine-tuné (retenu)** | **0,920** | **0,876** |
| LLM (simulé) | 0,773 | 0,751 |

- Le modèle entraîné est enregistré dans `models/camembert/`.
- Les métriques sont enregistrées dans `reports/`.
- Le notebook `notebooks/03_camembert.ipynb` recharge le modèle et analyse sa confiance. Au-dessus de 0,70, les 51 messages de test concernés sont tous bien classés.

**Option : évaluer un vrai LLM.** Il faut une clé d'API compatible OpenAI :

```powershell
$env:LLM_API_KEY = "votre-cle"
python src/evaluate_llm.py --backend api --model gpt-4o-mini --limit 20
```

---

## 8. Prompts (approche LLM)

Les prompts complets sont dans `docs/prompts.md`. Pour les afficher exactement tels qu'ils sont envoyés :

```powershell
python src/evaluate_llm.py --afficher-prompts
```

**Prompt système (zero-shot), version abrégée :**

```
Tu es un agent de routage des demandes étudiantes de l'EMSI.
Ta tâche : analyser un message d'étudiant (français, darija ou arabizi) et le classer
sur trois axes, puis renvoyer UNIQUEMENT un objet JSON.
Catégories : administratif, pedagogique, technique, financier, autre (avec définitions).
Urgence : faible, moyenne, elevee (temps et blocage). Sentiment : positif, neutre, negatif.
Règles : JSON seul, quatre clés exactes, valeurs en minuscules sans accent,
"confiance" entre 0 et 1, baisser la confiance si le message est ambigu.
Format attendu :
{"categorie": "...", "urgence": "...", "sentiment": "...", "confiance": 0.0}
```

**Prompt utilisateur :**

```
Message de l'étudiant :
"""{message}"""

Réponse JSON :
```

**Few-shot :** ajoute 15 exemples annotés avant le message (3 par catégorie), tirés uniquement du jeu d'entraînement.

**Validation :** la réponse est d'abord extraite, puis normalisée et validée par Pydantic, avec une relance en cas d'échec. Paramètres : `temperature = 0`, `seed = 42`.

---

## 9. Lancer l'API de classification

Dans un **premier terminal**, depuis la racine du projet, avec l'environnement activé :

```powershell
python -m uvicorn api.main:app --port 8001
```

Le journal doit afficher :

```
[API] Modèle chargé : camembert-base fine-tuné (camembert) (cpu)
INFO:     Uvicorn running on http://127.0.0.1:8001
```

**Vérification :**

- Ouvrez <http://127.0.0.1:8001/health>. La réponse doit contenir `"statut": "ok"` et `"mode": "camembert"`.
- Ouvrez <http://127.0.0.1:8001/docs> pour tester `/classify` dans Swagger : **Try it out**, puis **Execute**.

Exemple de réponse de `/classify` :

```json
{ "categorie": "technique", "urgence": "elevee", "sentiment": "neutre",
  "confiance": 0.7203, "modele_utilise": "camembert-base fine-tuné (camembert)" }
```

Laissez ce terminal ouvert.

---

## 10. Configurer le workflow n8n

### 10.1 Démarrer n8n dans Docker

Docker Desktop doit être démarré. Dans un terminal :

```powershell
docker run -it --rm --name n8n -p 5678:5678 `
  -e GENERIC_TIMEZONE="Africa/Casablanca" `
  -e WEBHOOK_URL="http://localhost:5678/" `
  -v n8n_data:/home/node/.n8n `
  docker.n8n.io/n8nio/n8n
```

Sous Linux ou macOS, remplacez les accents graves de fin de ligne par `\`. Sous Linux, ajoutez aussi `--add-host=host.docker.internal:host-gateway`.

Ouvrez ensuite <http://localhost:5678> et créez le compte administrateur local.

### 10.2 Importer le workflow

1. Cliquez sur **Workflows → Add workflow**.
2. Dans le menu `⋯`, choisissez **Import from file…**, puis sélectionnez `n8n/workflow.json`.
3. Vérifiez que les **17 nœuds** apparaissent.
4. Cliquez sur **Save**.

### 10.3 Vérifier l'URL de l'API

Ouvrez le nœud **Classification via l'API**. L'URL doit être :

```
http://host.docker.internal:8001/classify
```

Dans le conteneur Docker, `localhost` désigne le conteneur lui-même, et non votre ordinateur : `host.docker.internal` permet de joindre l'API lancée sur la machine. Si n8n est installé sans Docker (avec npm), utilisez `http://localhost:8001/classify`.

### 10.4 Créer le classeur Google Sheets

1. Créez un nouveau classeur Google Sheets.
2. Créez une feuille nommée exactement **`Historique`**, avec ces en-têtes en ligne 1 :
   `reference, horodatage, expediteur, texte, categorie, confiance, urgence, sentiment, priorite, decision, modele_utilise`
3. Créez une feuille nommée exactement **`Validation humaine`**, avec ces en-têtes en ligne 1 :
   `horodatage, expediteur, texte, categorie_proposee, confiance, urgence, sentiment, motif`
4. Copiez l'identifiant du classeur : c'est la partie de l'URL située entre `/d/` et `/edit`.

### 10.5 Créer l'identifiant Google Sheets (OAuth2)

**Dans la Google Cloud Console** (<https://console.cloud.google.com>) :

1. Créez un projet, par exemple `n8n-routage`.
2. Dans **APIs et services → Bibliothèque**, activez **Google Sheets API** et **Google Drive API**.
3. Dans **Écran de consentement OAuth** :
   - choisissez le type **Externe** ;
   - remplissez le nom de l'application et l'e-mail d'assistance ;
   - dans **Utilisateurs test**, ajoutez votre propre adresse Google.
4. Dans **Identifiants → Créer des identifiants → ID client OAuth** :
   - type **Application Web** ;
   - URI de redirection autorisé : `http://localhost:5678/rest/oauth2-credential/callback`.
5. Copiez le **Client ID** et le **Client Secret**. Ne les partagez jamais et ne les mettez pas dans Git.

**Dans n8n :**

1. Ouvrez **Credentials → Add credential → Google Sheets OAuth2 API**.
2. Collez le Client ID et le Client Secret.
3. Cliquez sur **Sign in with Google** et autorisez l'accès. Le message **Account connected** doit apparaître.

**Dans le workflow :** ouvrez les nœuds **Enregistrer dans l'historique** et **File de validation humaine**, puis pour chacun :

- sélectionnez cet identifiant ;
- choisissez votre classeur (ou remplacez `ID_GOOGLE_SHEET_HISTORIQUE` par son identifiant) ;
- choisissez la bonne feuille : `Historique` pour le premier, `Validation humaine` pour le second.

### 10.6 Créer l'identifiant SMTP

1. Dans n8n, ouvrez **Credentials → Add credential → SMTP**.
2. Renseignez l'hôte, le port, l'utilisateur et le mot de passe. Pour Gmail : hôte `smtp.gmail.com`, port `465`, SSL activé, et un mot de passe d'application.
3. Ouvrez les 5 nœuds **Notifier …** :
   - sélectionnez cet identifiant ;
   - remplacez les adresses **To** par vos adresses de test ;
   - remplacez l'adresse **From** par l'adresse autorisée par votre compte SMTP.

### 10.7 Publier le workflow

Cliquez sur **Save**, puis sur **Publish**. L'URL de production `http://localhost:5678/webhook/routage-em` écoute alors en permanence. Après chaque modification du workflow, refaites **Save** puis **Publish**.

---

## 11. Lancer l'interface Gradio

Dans un **deuxième terminal**, avec l'environnement activé :

```powershell
python app.py
```

Ouvrez <http://127.0.0.1:7860>. L'interface envoie le message au webhook n8n et affiche la vraie décision du workflow.

Pour suivre une exécution nœud par nœud dans n8n, utilisez l'URL de test. Dans ce cas, cliquez sur **Execute workflow** dans n8n avant chaque envoi :

```powershell
$env:EMSI_WEBHOOK_URL = "http://localhost:5678/webhook-test/routage-em"
python app.py
```

---

## 12. Résultat attendu (output) : trois tests de contrôle

| Test | Message | Résultat attendu |
|---|---|---|
| 1. Routage automatique | « Bonjour, je n'arrive pas à me connecter au wifi de l'école, c'est urgent. » | Carte **verte** : Support informatique, confiance ≈ 0,72, priorité **P1**. Un e-mail est envoyé au service technique et une ligne apparaît dans `Historique`. |
| 2. Validation humaine | « merci beaucoup pour votre aide, bonne continuation » | Carte **orange** : confiance ≈ 0,35. Une ligne apparaît dans `Validation humaine` avec `motif = confiance_insuffisante`. |
| 3. Panne de l'API | arrêter l'API (Ctrl + C dans le terminal 1), puis renvoyer un message | Carte **orange** : une ligne apparaît dans `Validation humaine` avec `motif = api_indisponible_timeout_ou_erreur_http`. La demande n'est pas perdue. |

Chaque exécution est aussi visible dans n8n, dans l'onglet **Executions**. Une exécution complète dure environ 2 secondes.

---

## 13. Erreurs fréquentes et dépannage

**`[Errno 10048] error while attempting to bind on address ('127.0.0.1', 8000)`**
Le port est déjà utilisé par un autre programme. C'est pour cela que ce projet utilise le port 8001. Si le 8001 est pris aussi, choisissez un autre port (par exemple `--port 8002`) et mettez la même valeur dans l'URL du nœud **Classification via l'API**.

**Le nœud HTTP renvoie `404 {"detail":"Not Found"}`**
n8n appelle un autre service que notre API, en général parce que le port est mauvais. Vérifiez que l'URL du nœud est `http://host.docker.internal:8001/classify`, et que l'API tourne bien sur 8001 (<http://127.0.0.1:8001/health>).

**Connexion refusée ou `ECONNREFUSED` sur le nœud HTTP**
L'API n'est pas lancée, ou l'URL utilise `localhost` alors que n8n tourne dans Docker. Utilisez `host.docker.internal`.

**`422` avec `"texte" Field required`**
Le nœud a été exécuté seul (**Execute step**), sans données en entrée. Lancez le workflow complet, en envoyant un message depuis Gradio ou avec `curl`.

**Google Sheets : « needs to be reconnected » ou « invalid_grant »**
Le jeton OAuth a expiré : en mode « test », Google le limite à 7 jours. Ouvrez l'identifiant dans n8n et cliquez de nouveau sur **Sign in with Google**. Faites-le la veille de toute démonstration.

**`Credential with ID … could not be found`**
Un nœud pointe encore vers un identifiant supprimé. Ouvrez les nœuds Google Sheets (et e-mail), puis sélectionnez le nouvel identifiant.

**« Output data redacted » dans une ancienne exécution**
Ce n'est pas une erreur. n8n masque les données des exécutions liées à un identifiant supprimé. Relancez une nouvelle exécution.

**Les lignes arrivent dans la mauvaise feuille, ou elles sont vides**
- Vérifiez que **Enregistrer dans l'historique** pointe vers `Historique`, et **File de validation humaine** vers `Validation humaine`.
- Vérifiez les en-têtes de la ligne 1 (section 10.4).

**L'URL `/webhook-test/...` ne répond plus après un envoi**
L'URL de test accepte un seul envoi par clic sur **Execute workflow**. Pour un fonctionnement continu, publiez le workflow et utilisez `/webhook/routage-em`.

**Carte rouge dans Gradio**
n8n est arrêté, ou le workflow n'est pas publié. Vérifiez Docker et n8n (<http://localhost:5678>), puis refaites **Save** et **Publish**.

**`/health` renvoie `"statut": "degrade"`**
Le dossier `models/camembert/` est absent. Lancez `python src/train_camembert.py`. En attendant, l'API utilise un classifieur lexical de secours.

**Erreur de DLL avec `sentencepiece` sous Windows**
Le projet charge le tokenizer rapide (`tokenizer.json`) avec `PreTrainedTokenizerFast` : aucune action n'est nécessaire. Si vous écrivez votre propre code, n'utilisez pas `CamembertTokenizer`.

**`Activate.ps1 cannot be loaded because running scripts is disabled`**
Dans PowerShell : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, puis relancez l'activation.

**`UnicodeEncodeError` (cp1252) en affichant des accents dans le terminal Windows**
Lancez `$env:PYTHONIOENCODING = "utf-8"` avant la commande Python.

**L'e-mail n'est pas envoyé**
- Vérifiez l'identifiant SMTP. Avec Gmail, il faut un mot de passe d'application, pas le mot de passe du compte.
- L'adresse **From** doit être autorisée par le compte SMTP.
- L'exécution en échec apparaît en rouge dans **Executions**.

---

## 14. Limites connues

- Le corpus est **synthétique** : il reste à valider sur de vrais messages.
- Le test ne compte que **75 messages**, dont 6 « autre ».
- Les scores du LLM viennent d'un **simulateur**, pas d'un vrai LLM.
- L'urgence et le sentiment sont estimés par des **règles lexicales**.
- Le seuil de 0,70 est vérifié sur le test, mais **pas calibré** sur des données réelles.
- Envoyer deux fois le même message crée deux lignes : l'**idempotence n'est pas garantie**.

---

## 15. Récapitulatif : lancer la démo en 3 terminaux

| Terminal | Commande | Vérification |
|---|---|---|
| 1. API | `python -m uvicorn api.main:app --port 8001` | <http://127.0.0.1:8001/health> renvoie `"statut": "ok"` |
| Docker | n8n démarré, workflow **publié** | <http://localhost:5678> |
| 2. Interface | `python app.py` | <http://127.0.0.1:7860> |

Documentation détaillée dans le dépôt : `README.md`, `api/README.md`, `docs/workflow_n8n.md`, `docs/prompts.md`, `docs/architecture_projet.html`.
