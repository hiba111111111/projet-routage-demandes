# Workflow n8n — routage automatique des demandes étudiantes EMSI

Ce document décrit le workflow d'automatisation qui relie le formulaire étudiant
à l'API de classification du projet (partie 7) et aux services de l'école.
Le fichier exporté est [`n8n/workflow.json`](../n8n/workflow.json) :

| Élément | Valeur |
| --- | --- |
| Nom du workflow | `Routage des demandes etudiantes EMSI` |
| Déclencheur | webhook `POST /webhook/routage-em` |
| Service appelé | `POST http://host.docker.internal:8001/classify` |
| Seuil de confiance | `0,70` |
| Nœuds | 17 (dont 1 note explicative, aucun nœud purement décoratif ailleurs) |
| Sorties possibles | routage automatique, ou file de validation humaine |

> Les libellés internes du workflow sont volontairement sans accents
> (`categorie`, `pedagogie`, `Preparer les donnees de routage`) : les noms de
> nœuds et les clés servent d'identifiants dans n8n et dans Google Sheets, et un
> accent mal encodé selon le système d'exploitation y casse les expressions.
> La prose, elle, reste en français accentué.

## 1. Objectif et place dans le projet

Les parties précédentes ont produit un modèle capable de classer un message
étudiant, puis une API qui l'expose. Il manquait le maillon opérationnel : ce qui
se passe *après* la prédiction. Le workflow assure trois rôles :

1. **Ingestion** — recevoir le message, quel que soit le canal d'entrée
   (formulaire web, e-mail déjà transformé en JSON par un autre workflow, test
   manuel).
2. **Décision** — appeler l'API, contrôler la réponse, et décider si la
   prédiction est suffisamment fiable pour être appliquée sans intervention.
3. **Action** — notifier le bon service, journaliser la demande, et basculer les
   cas douteux vers une file de validation humaine.

Le principe directeur est celui d'un **routage sous supervision** : la machine
traite les cas nets, l'humain garde la main sur les cas ambigus. Un faux routage
silencieux coûte plus cher à l'école qu'un message en attente pendant une heure.

## 2. Vue d'ensemble du flux

```
                     ┌───────────────────────────┐
  POST /webhook/  →  │ 1. Réception (Webhook)    │
  routage-em          └─────────────┬─────────────┘
                                    ▼
                     ┌───────────────────────────┐
                     │ 2. Normaliser la demande  │  texte, expediteur, canal, recu_le
                     └─────────────┬─────────────┘
                                    ▼
                     ┌───────────────────────────┐   erreur / timeout
                     │ 3. Classification (HTTP)  ├──────────────┐
                     └─────────────┬─────────────┘              │
                                   ▼                            │
                     ┌───────────────────────────┐   non        │
                     │ 4. Réponse exploitable ?  ├──────────────┤
                     └─────────────┬─────────────┘              │
                                   │ oui                        │
                                   ▼                            │
                     ┌───────────────────────────┐              │
                     │ 5. Préparer le routage    │  priorite P1/P2/P3
                     └─────────────┬─────────────┘              │
                                   ▼                            │
                     ┌───────────────────────────┐   < 0,70     │
                     │ 6. Confiance ≥ 0,70 ?     ├──────────────┤
                     └─────────────┬─────────────┘              │
                                   │ oui                        ▼
                                   ▼                ┌───────────────────────────┐
                     ┌───────────────────────────┐  │ 14. File de validation    │
                     │ 7. Aiguillage (Switch)    │  │     humaine (Sheets)      │
                     └──┬───┬───┬───┬───┬────────┘  └─────────────┬─────────────┘
                        │   │   │   │   │                           ▼
                        ▼   ▼   ▼   ▼   ▼               ┌───────────────────────┐
                       8   9  10  11  12                 │ 16. Réponse « en      │
           (e-mail aux 5 services concernés)             │     attente »         │
                        └───┴─┬─┴───┴───┘                 └───────────────────────┘
                              ▼
                ┌───────────────────────────┐
                │ 13. Historique (Sheets)   │
                └─────────────┬─────────────┘
                              ▼
                ┌───────────────────────────┐
                │ 15. Réponse « routé »     │
                └───────────────────────────┘
```

## 3. Description détaillée des nœuds

### 3.1 `Reception de la demande` — Webhook (déclencheur)

- **Type** : `n8n-nodes-base.webhook`, méthode `POST`, chemin `routage-em`
  (`/webhook/routage-em` une fois le workflow actif).
- **Rôle** : point d'entrée du workflow. Il rend le workflow réutilisable par
  n'importe quel front : formulaire HTML, Google Forms via un relais, script
  Python, ou un premier workflow n8n qui transforme un e-mail entrant en JSON.
- **Mode de réponse** : `responseNode`. Le webhook ne répond pas tout de suite :
  la réponse HTTP est produite explicitement en fin de branche par les nœuds 15
  ou 16. L'appelant sait ainsi si sa demande a été routée ou mise en attente,
  au lieu de recevoir un « OK » générique.
- **Corps attendu** :

```json
{ "message": "salam, bghit echeancier dyal frais, 3afak bzerba", "email": "etudiant@emsi.ma" }
```

### 3.2 `Normaliser la demande` — Set

- **Type** : `n8n-nodes-base.set`.
- **Rôle** : aplatir l'entrée. Le champ texte est cherché sous `message`, `texte`
  ou `text` ; l'expéditeur sous `email` ou `expediteur` (avec `anonyme` par
  défaut). On produit quatre champs stables : `texte`, `expediteur`, `canal`,
  `recu_le`.
- **Pourquoi ce nœud** : sans lui, chaque expression suivante devrait répéter la
  cascade de `||`, et un changement de format d'entrée obligerait à modifier tout
  le workflow. C'est le seul endroit où le format d'entrée est connu.
- **Détail important** : le texte est `.trim()`é. Un message vide partira quand
  même vers l'API (qui répond 422) puis vers la file de validation ; le workflow
  ne filtre pas silencieusement.

### 3.3 `Classification via l'API` — HTTP Request

- **Type** : `n8n-nodes-base.httpRequest` (v4.2).
- **Rôle** : `POST http://host.docker.internal:8001/classify` avec
  `{"texte": "<message>"}` en `Content-Type: application/json`.
- **Paramètres de robustesse** :
  - `timeout: 15000` — au-delà de 15 s, on considère le service indisponible.
    Le modèle tourne sur CPU et répond en moins d'une seconde sur un message
    court ; 15 s laisse de la marge sans bloquer l'appelant.
  - `retryOnFail: true`, `maxTries: 2`, `waitBetweenTries: 2000` — une erreur
    réseau transitoire est retentée une fois, 2 s plus tard.
  - `onError: continueErrorOutput` — une erreur ne casse pas l'exécution : elle
    sort par la **deuxième sortie** du nœud, branchée sur la file de validation
    humaine. C'est la pièce maîtresse de la tolérance aux pannes.
- **Réponse attendue** (partie 7) :

```json
{
  "categorie": "financier",
  "urgence": "elevee",
  "sentiment": "neutre",
  "confiance": 0.6073,
  "modele_utilise": "camembert-base fine-tuné (camembert)"
}
```

### 3.4 `Reponse exploitable ?` — If (contrôle du contrat)

- **Type** : `n8n-nodes-base.if`.
- **Rôle** : vérifier que la réponse respecte le contrat avant d'agir dessus.
  Trois conditions cumulatives :
  1. `categorie` existe ;
  2. `confiance` existe et est numérique (test `exists` de type nombre) ;
  3. `categorie` correspond à l'expression régulière
     `/^(administratif|p[eé]dagogique|technique|financier|autre)$/i` : la casse
     et l'accent de « pédagogique » sont tolérés, toute autre valeur est rejetée.
     La catégorie est ensuite normalisée (minuscules, sans accent) au nœud 5.
- **Branche fausse** : réponse invalide (JSON inattendu, proxy qui renvoie du
  HTML, champ renommé après une évolution de l'API) → file de validation
  humaine, avec `motif = reponse_invalide`.
- **Justification** : un workflow qui fait confiance à la forme d'une réponse
  distante casse en production au premier changement de version. Ce nœud est le
  garde-fou qui rend l'intégration durable.

### 3.5 `Preparer les donnees de routage` — Set

- **Type** : `n8n-nodes-base.set`.
- **Rôle** : dériver les champs métier utilisés par les nœuds suivants :
  - `reference` : `DEM-AAAAMMJJ-HHMMSS`, identifiant lisible de la demande ;
  - `categorie`, `confiance`, `urgence`, `sentiment`, `modele_utilise` :
    recopiés de l'API, avec valeurs par défaut ;
  - `priorite` : `P1` si urgence `elevee`, `P2` si `moyenne`, `P3` sinon ;
  - `decision` : `routage_automatique` ou `validation_humaine` selon le seuil ;
  - `horodatage` : date ISO de traitement.
- **Note de conception** : l'urgence **ne décide pas** du routage, elle décide de
  la priorité. Elle est produite par une heuristique lexicale (partie 7) : elle
  est utile pour trier une boîte partagée, pas pour choisir un service.

### 3.6 `Confiance suffisante (0,70) ?` — If (seuil)

- **Type** : `n8n-nodes-base.if`, condition unique `confiance >= 0.7`.
- **Rôle** : matérialiser la règle de décision du projet.
- **Pourquoi 0,70** : c'est le seuil retenu dans la partie 7 pour distinguer une
  prédiction nette d'une prédiction hésitante ; les messages d'accuracy élevée du
  modèle se situent largement au-dessus (0,72 sur l'exemple du wifi, 0,92
  d'accuracy sur le jeu de test), tandis que la classe `autre` — la plus dure du
  projet (F1 0,600) — produit typiquement des scores entre 0,35 et 0,45. À ce
  niveau, un routage automatique n'apporte pas de garantie.
- **Branche fausse** : file de validation humaine, `motif = confiance_insuffisante`.

### 3.7 `Aiguillage par categorie` — Switch

- **Type** : `n8n-nodes-base.switch` (v3), une règle par catégorie, sorties
  renommées (`administratif`, `pedagogique`, `technique`, `financier`, `autre`).
- **Rôle** : transformer la catégorie prédite en service destinataire.
- **Sortie de secours** : `inconnue` (6e sortie, `fallbackOutput: extra`),
  branchée sur la file de validation humaine avec `motif = reponse_invalide`.
  La liste des catégories a déjà été validée par le nœud 4, donc ce cas ne
  devrait jamais se produire ; s'il se produit (bug, évolution de l'API), la
  demande n'est ni perdue ni routée au hasard : elle part chez un opérateur.

### 3.8 `Notifier scolarite` / `Notifier pedagogie` / `Notifier support informatique` / `Notifier service financier` / `Notifier accueil / orientation` — Email

- **Type** : `n8n-nodes-base.emailSend` (SMTP), un nœud par service.
- **Rôle** : envoyer au service concerné un message contenant la référence, la
  catégorie, la confiance, l'urgence, le sentiment, le modèle utilisé et le texte
  d'origine. L'objet commence par la priorité (`[P1]`), ce qui permet de trier la
  boîte de réception sans ouvrir les messages.
- **Destinataires** (à remplacer par les adresses réelles) :

| Catégorie | Destinataire du fichier |
| --- | --- |
| `administratif` | `scolarite@emsi.ma` |
| `pedagogique` | `pedagogie@emsi.ma` |
| `technique` | `support@emsi.ma` |
| `financier` | `finance@emsi.ma` |
| `autre` | `accueil@emsi.ma` |

- **Pourquoi cinq nœuds plutôt qu'un nœud unique paramétré** : la lisibilité du
  graphe. En soutenance, cinq branches nommées se lisent d'un coup d'œil ; un
  destinataire calculé par expression masque la règle métier.

### 3.9 `Enregistrer dans l'historique` — Google Sheets (append)

- **Type** : `n8n-nodes-base.googleSheets`, feuille `Historique`.
- **Rôle** : journaliser chaque demande routée automatiquement (référence, date,
  expéditeur, texte, catégorie, confiance, urgence, sentiment, priorité,
  décision, modèle).
- **Mapping explicite** : ce nœud reçoit la sortie du nœud e-mail (`accepted`,
  `envelope`, `messageId`…), pas les données de la demande. Les colonnes sont
  donc lues par référence nommée, `$('Preparer les donnees de routage').item.json.*`
  et `$('Normaliser la demande').item.json.*`, en mode *Map Each Column
  Manually*. Avec `$json.*` ou le mode *Map Automatically*, la ligne serait vide
  et les champs SMTP seraient ajoutés comme colonnes parasites.
- **Pourquoi un tableur** : c'est le tableau de bord minimal attendu par un
  service scolarité, il ne demande aucune infrastructure, et il fournit les
  données nécessaires pour mesurer a posteriori le taux de routage automatique.
  En production, la même étape s'écrirait dans PostgreSQL ou dans un outil de
  ticketing.

### 3.10 `File de validation humaine` — Google Sheets (append)

- **Type** : `n8n-nodes-base.googleSheets`, feuille `Validation humaine`.
- **Rôle** : recevoir les trois familles de cas douteux, distinguées par le
  champ `motif` :
  - `confiance_insuffisante` : l'API a répondu, mais sous le seuil ;
  - `reponse_invalide` : la réponse ne respecte pas le contrat ;
  - `api_indisponible_timeout_ou_erreur_http` : l'API n'a pas répondu ou a
    renvoyé une erreur HTTP.
- **Détail technique** : ce nœud peut recevoir des items très différents (réponse
  d'erreur n8n, réponse hors contrat, prédiction peu sûre). Les champs issus de
  la classification sont donc lus avec des valeurs de repli
  (`$json.categorie || 'inconnue'`), et le texte d'origine est récupéré
  directement depuis le nœud de normalisation via
  `$('Normaliser la demande').item.json.texte`. Sans cette référence explicite,
  le texte serait perdu sur la branche d'erreur du nœud HTTP, qui ne transporte
  pas la requête initiale.
- **Calcul du motif** : `$json.error` présent → `api_indisponible_timeout_ou_erreur_http` ;
  sinon `decision = validation_humaine` (champ posé par le nœud 5) →
  `confiance_insuffisante` ; sinon → `reponse_invalide` (branche fausse du nœud 4
  ou sortie de secours du Switch).
- **Traitement humain** : l'opérateur ouvre la feuille, corrige la catégorie
  proposée et transmet au bon service. Chaque ligne corrigée est une donnée
  d'entraînement potentielle pour la prochaine itération du modèle.

### 3.11 `Repondre : routage effectue` / `Repondre : validation humaine` — Respond to Webhook

- **Type** : `n8n-nodes-base.respondToWebhook`.
- **Rôle** : fermer la requête HTTP entrante avec un JSON explicite :

```json
{ "statut": "route", "reference": "DEM-20261115-143012", "categorie": "technique",
  "confiance": 0.7203, "urgence": "elevee", "priorite": "P1" }
```

```json
{ "statut": "en_attente_validation", "motif": "confiance_insuffisante" }
```

- **Origine des valeurs** : la réponse « routé » lit ses champs dans
  `$('Preparer les donnees de routage').item.json`, et la réponse « en attente »
  relit le champ `motif` de la ligne écrite par `File de validation humaine`
  (`api_indisponible_timeout_ou_erreur_http`, `confiance_insuffisante` ou
  `reponse_invalide`). On ne lit pas `$json.error` à cet endroit : l'item reçu est
  la sortie du nœud Google Sheets, qui ne contient plus l'erreur HTTP d'origine.

- Les deux réponses sont en HTTP 200 : la demande a bien été **acceptée**. Un
  code d'erreur laisserait croire à l'appelant que le message est perdu, alors
  qu'il est enregistré dans la file. Le champ `statut` porte la nuance.

### 3.12 `Sticky Note`

Note purement documentaire (aucune connexion, aucune exécution) : elle rappelle
au premier coup d'œil le seuil, les prérequis et le rôle des branches. Utile lors
de l'import sur une nouvelle instance.

## 4. Gestion des cas d'erreur

| Cas | Détection | Sortie | Conséquence |
| --- | --- | --- | --- |
| API arrêtée / mauvais port | erreur de connexion sur le nœud HTTP | 2e sortie du nœud 3 | ligne en file, `motif = api_indisponible_timeout_ou_erreur_http` |
| Timeout (> 15 s) | `timeout` du nœud HTTP | idem | idem, après une tentative de reprise |
| Erreur HTTP 5xx (modèle non chargé, 503) | `onError: continueErrorOutput` | idem | idem |
| Requête refusée (422 : texte vide, > 5 000 caractères) | statut 4xx traité comme erreur | idem | ligne en file : le message est conservé, pas perdu |
| JSON inattendu / catégorie inconnue | nœud 4 « Réponse exploitable ? » | branche fausse | ligne en file, `motif = reponse_invalide` |
| Confiance < 0,70 | nœud 6 | branche fausse | ligne en file, `motif = confiance_insuffisante` |
| Panne SMTP | erreur du nœud e-mail | l'exécution échoue et apparaît en rouge dans n8n | la demande reste dans l'exécution ; relancer après correction |
| Feuille Google absente / droits insuffisants | erreur du nœud Sheets | exécution en échec | idem |

Principes retenus :

- **Aucune perte silencieuse.** Toute anomalie produit soit une ligne en file,
  soit une exécution en erreur visible dans n8n. Rien n'est ignoré.
- **Pas de `continueOnFail` global.** Les erreurs d'écriture (e-mail, Sheets) ne
  sont pas masquées : si le service n'a pas été notifié, l'exploitant doit le
  savoir.
- **Reprise limitée.** Deux tentatives maximum sur l'API : au-delà, on considère
  qu'il s'agit d'une panne et non d'un incident réseau, et l'appelant est
  informé immédiatement plutôt que de l'attendre 45 s.
- **Redémarrage.** Le fichier étant versionné dans Git, restaurer une version
  antérieure du workflow est une opération de quelques secondes.

## 5. Importer et exécuter le workflow dans une instance n8n locale

### 5.1 Option A — Docker (recommandée)

```bash
docker run -it --rm \
  --name n8n \
  -p 5678:5678 \
  -e GENERIC_TIMEZONE="Africa/Casablanca" \
  -e WEBHOOK_URL="http://localhost:5678/" \
  -v n8n_data:/home/node/.n8n \
  docker.n8n.io/n8nio/n8n
```

Puis ouvrir <http://localhost:5678> et créer le compte administrateur local.

### 5.2 Option B — npm

```bash
npm install n8n -g
n8n start
```

L'interface est également servie sur <http://localhost:5678>.

### 5.3 Import du fichier

1. Dans n8n : **Workflows → Add workflow**, puis menu `⋯` → **Import from
   file…** et choisir `n8n/workflow.json`.
   Variante par copier-coller : ouvrir le fichier, copier son JSON, cliquer dans
   le canevas vide puis `Ctrl+V`.
2. Vérifier que les 17 nœuds apparaissent et que le graphe est complet : les
   nœuds restent visibles même sans identifiants configurés.
3. Enregistrer le workflow (**Save**). Il est importé **inactif**
   (`"active": false`) : aucune exécution ne part tant que l'activation n'est pas
   demandée.

### 5.4 Configuration des identifiants

| Nœud(s) | Identifiant à créer dans n8n |
| --- | --- |
| 5 × `Notifier …` | **SMTP** (hôte, port, utilisateur, mot de passe, expéditeur autorisé) |
| `Enregistrer dans l'historique`, `File de validation humaine` | **Google Sheets OAuth2** |

Puis, pour les deux nœuds Google Sheets, remplacer `ID_GOOGLE_SHEET_HISTORIQUE`
par l'identifiant réel du classeur (la partie située entre `/d/` et `/edit` dans
l'URL) et créer deux feuilles : `Historique` et `Validation humaine`, avec les
en-têtes listés en 3.9 et 3.10.

### 5.5 Point d'attention : `localhost` vu depuis Docker

Un conteneur n8n ne voit pas le `localhost` de la machine hôte. Le fichier
exporté vise donc la configuration de démonstration (n8n dans Docker Desktop,
API FastAPI sur l'hôte) et appelle :

```
http://host.docker.internal:8001/classify
```

Si n8n est installé sans Docker (option B, npm), remplacer cette URL par
`http://localhost:8001/classify`.

**Pourquoi le port 8001 ?** Sur la machine de démonstration, le port 8000 est
déjà occupé par un autre conteneur Docker ; Uvicorn échoue alors avec
`[Errno 10048] error while attempting to bind on address ('127.0.0.1', 8000)`.
L'API est donc lancée sur `--port 8001`, et le nœud `Classification via l'API`
pointe vers ce port. Si l'on change de port, il faut modifier les deux à la fois :
un nœud HTTP qui vise le mauvais port reçoit une erreur (404 ou connexion
refusée) et la demande part en file de validation humaine.

Sous Linux sans Docker Desktop, utiliser l'adresse IP du pont Docker
(`ip addr show docker0`) ou ajouter `--add-host=host.docker.internal:host-gateway`
à la commande `docker run`. Si les deux services sont conteneurisés, les placer
sur un même réseau Docker et appeler le service par son nom.

### 5.6 Test de bout en bout

1. Lancer l'API depuis la racine du projet :

```bash
.venv/Scripts/python -m uvicorn api.main:app --port 8001
```

2. Vérifier qu'elle répond : `curl http://localhost:8001/health` doit renvoyer
   `"statut": "ok"`.
3. Dans n8n, ouvrir le workflow et cliquer sur **Listen for test event** sur le
   nœud Webhook, puis envoyer une demande :

```bash
curl -X POST http://localhost:5678/webhook-test/routage-em \
  -H "Content-Type: application/json" \
  -d '{"message": "bonjour, je n'"'"'arrive pas à me connecter au wifi de l'école, c'est urgent", "email": "etudiant@emsi.ma"}'
```

4. Exécuter ensuite les trois scénarios de contrôle :

| Scénario | Message | Attendu |
| --- | --- | --- |
| Routage automatique | le message wifi ci-dessus | e-mail au support, ligne dans `Historique`, réponse `route` |
| Confiance faible | « merci beaucoup pour votre aide, bonne continuation » (confiance ≈ 0,35) | ligne dans `Validation humaine`, réponse `en_attente_validation` |
| API arrêtée | couper Uvicorn puis renvoyer un message | ligne dans `Validation humaine` avec `motif = api_indisponible…`, réponse `en_attente_validation`, aucune erreur bloquante |

5. Pour un fonctionnement continu, publier le workflow (**Save** puis
   **Publish**) : l'URL de production `/webhook/routage-em` (sans `-test`) écoute
   alors en permanence, sans clic entre deux envois. C'est l'URL qu'utilise
   l'interface Gradio (`app.py`) par défaut. Les exécutions ne s'affichent plus
   en direct sur le canevas mais dans l'onglet **Executions**. Après toute
   modification du workflow, refaire **Save** puis **Publish**.

   L'URL de test `/webhook-test/routage-em` n'existe que pendant une écoute
   (**Execute workflow**) et n'accepte qu'un seul envoi par clic : elle sert au
   débogage, quand on veut voir chaque nœud s'exécuter.

## 6. Limites assumées

- **Un seul canal en entrée.** Le webhook suppose qu'un formulaire ou un relais
  e-mail fournit du JSON. Brancher directement une boîte IMAP est possible avec
  le nœud *Email Trigger (IMAP)*, au prix d'un parsing MIME qui sort du cadre de
  cette partie.
- **Notification par e-mail uniquement.** Un vrai déploiement viserait un outil
  de ticketing (GLPI, Jira) via son API ; les nœuds e-mail sont ici les
  équivalents légers et démontrables.
- **Pas de réponse à l'étudiant.** Le workflow notifie les services, pas
  l'étudiant. Un accusé de réception automatique serait la prochaine brique
  naturelle.
- **Seuil fixe.** 0,70 est un choix de départ, pas un optimum mesuré : faute
  d'historique de routage, il n'existe pas encore de courbe précision/couverture
  pour le calibrer. La feuille `Historique` est précisément ce qui permettra de
  le faire après quelques semaines d'usage.
- **Idempotence non garantie.** Renvoyer deux fois le même message crée deux
  lignes. Une clé d'idempotence transmise par le formulaire serait nécessaire en
  production.
- **Identifiants propres à chaque instance.** Le workflow a été importé et
  exécuté de bout en bout dans n8n (Docker Desktop, n8n 2.x) : routage
  automatique, e-mail au service, ligne dans `Historique` et réponse `route`
  affichée par Gradio. Le fichier versionné ne contient en revanche ni les
  identifiants SMTP / Google Sheets, ni l'identifiant réel du classeur
  (`ID_GOOGLE_SHEET_HISTORIQUE`) : ils sont à reconfigurer après chaque import.
  Un identifiant Google OAuth2 en mode « test » expire au bout de 7 jours ; il
  suffit alors de cliquer sur **Sign in with Google** dans l'identifiant n8n.
