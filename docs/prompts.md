# Prompts et validation des sorties LLM

Partie 5 du projet : routage des demandes étudiantes par **prompting** (sans entraînement de modèle). Ce document contient les prompts effectivement envoyés par `src/evaluate_llm.py` — le script est la source de vérité, `python src/evaluate_llm.py --afficher-prompts` les imprime à l'identique — ainsi que la stratégie de validation du JSON de sortie.

## 1. Contrat de sortie

Le LLM doit produire un objet JSON à quatre clés, sans texte autour :

| Clé | Type | Valeurs autorisées | Rôle dans le routage |
| --- | --- | --- | --- |
| `categorie` | chaîne | `administratif`, `pedagogique`, `technique`, `financier`, `autre` | service destinataire |
| `urgence` | chaîne | `faible`, `moyenne`, `elevee` | priorisation dans la file |
| `sentiment` | chaîne | `positif`, `neutre`, `negatif` | ton de la réponse / escalade |
| `confiance` | nombre | `0.0` à `1.0` | seuil de tri humain |

```json
{"categorie": "financier", "urgence": "elevee", "sentiment": "neutre", "confiance": 0.9}
```

Les libellés sont **sans accent** (`elevee`, `negatif`) pour coïncider exactement avec les étiquettes du corpus (`data/processed/*.csv`) : cela évite une table de correspondance fragile au moment de comparer prédictions et annotations.

Pourquoi quatre clés et pas seulement la catégorie : le projet annote aussi l'urgence et le sentiment (cf. `docs/01_cadrage.md`), et la confiance auto-déclarée permet de router vers le tri humain les messages incertains au lieu de les envoyer au mauvais service.

## 2. Prompt zero-shot

Le prompt système décrit le rôle, la taxonomie, les trois axes et le contrat JSON. Aucun exemple n'est fourni : les définitions font office de spécification.

```text
Tu es un agent de routage des demandes étudiantes de l'EMSI (École marocaine des sciences de l'ingénieur).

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
{"categorie": "...", "urgence": "...", "sentiment": "...", "confiance": 0.0}
```

Le message est envoyé séparément, dans un prompt utilisateur minimal :

```text
Message de l'étudiant :
"""
{salam, chhal baqi 3lia f frais de scolarité? 3ndi dedaline lyoum 3afak}
"""

Réponse JSON :
```

Choix de conception :

- **Catégories** : reprises mot pour mot du cadrage, avec les cas frontières déjà tranchés (relevé de notes → `administratif`, notes d'examen → `pedagogique`, stage/PFE → `administratif`).
- **Urgence** : définie par « temps + blocage », la règle d'arbitrage du cadrage, plutôt que par des mots-clés — un LLM peut ainsi traiter un « je passe demain » sans mot « urgent ».
- **Langue** : la consigne mentionne explicitement darija/arabizi, très présents dans le corpus (27 % des messages).
- **Confiance** : demandée comme probabilité, pour servir de seuil de tri humain.
- **Sortie stricte** : aucune prose, pas de Markdown, pour que le parsing soit déterministe. La consigne est répétée dans le prompt *et* vérifiée par Pydantic (section 4), car un LLM n'obéit jamais à 100 %.

## 3. Prompt few-shot

Le second prompt ajoute **15 exemples annotés, 3 par catégorie**, insérés avant le message à classer.

Choix des exemples :

- ils viennent tous de `data/processed/train.csv` : **le jeu de test reste intouché** (aucune fuite) ;
- diversité volontaire : 6 messages en darija/arabizi (`bghit`, `dyali`, `ma khdamch`, `kayt9te3`…), les trois niveaux d'urgence, les trois tons, des messages courts (« acces salle info? ») et longs ;
- cas frontières inclus : convention de stage (administratif) vs changement de groupe de TD (pédagogique), pénalité (financier) vs attestation (administratif) ;
- `autre` est illustré par ses trois motifs réels : message multi-services, remerciement, demande trop vague.

Le zéro-shot doit deviner deux choses mal spécifiées : la frontière `administratif`/`pedagogique` quand le message parle de « notes », et l'échelle d'urgence (un « 3afak » n'est pas une urgence élevée). Les exemples fixent ces conventions par l'exemple plutôt que par la définition.

Coût : le prompt few-shot pèse environ deux fois et demie le zéro-shot (551 → 1 357 tokens mesurés avec le message réduit `<message>` ; champ `tokens_prompt` dans `reports/metriques_llm.json`).

Prompt utilisateur complet (les 15 exemples, puis le message à classer) :

```text
Voici des exemples de messages déjà traités, pour calibrer la catégorie, le niveau d'urgence et le ton :

Message : """madame, monsieur, je souhaiterais obtennir une attestation de scolarité pour mon dossier de visa."""
Réponse : {"categorie": "administratif", "urgence": "faible", "sentiment": "neutre", "confiance": 0.93}

Message : """salam, convention de stage dyali f entreprise, wach khessni nji l'ecole? 3afak bzerba hadchi ma mzyan, 3afak"""
Réponse : {"categorie": "administratif", "urgence": "elevee", "sentiment": "negatif", "confiance": 0.88}

Message : """bonsoir, carte etudiante perdue, duplicata? franchement, ce n'est pas normal de laisser les étudiants sans réponse."""
Réponse : {"categorie": "administratif", "urgence": "moyenne", "sentiment": "negatif", "confiance": 0.9}

Message : """bsr serait-il possible de changer de groupe de td pour gestion de projet?"""
Réponse : {"categorie": "pedagogique", "urgence": "moyenne", "sentiment": "neutre", "confiance": 0.91}

Message : """3afak, cours dyal anglais ma kaynach had l simana"""
Réponse : {"categorie": "pedagogique", "urgence": "moyenne", "sentiment": "neutre", "confiance": 0.84}

Message : """pourrais-je avoir le polycopié du cours de java? je ne peux plus avancer sans votre retour aujourd'hui."""
Réponse : {"categorie": "pedagogique", "urgence": "elevee", "sentiment": "neutre", "confiance": 0.87}

Message : """bsr, je n'arrive pas à me connecter au réseau wifi de l'école avec mon téléphone."""
Réponse : {"categorie": "technique", "urgence": "moyenne", "sentiment": "neutre", "confiance": 0.94}

Message : """j'ai oublié mon mot de pase et je ne peux plus consulter mes notes. 3afak choufou m3ana"""
Réponse : {"categorie": "technique", "urgence": "elevee", "sentiment": "neutre", "confiance": 0.92}

Message : """bsr, vpn kayt9te3 bzaf chhal men merra w ana kansowel"""
Réponse : {"categorie": "technique", "urgence": "moyenne", "sentiment": "negatif", "confiance": 0.85}

Message : """salam, bghit echeancier dyal frais, 3afak 3afak bzerba 3afak jawbouni"""
Réponse : {"categorie": "financier", "urgence": "elevee", "sentiment": "neutre", "confiance": 0.9}

Message : """bonjour, la pénalité appliquée sur mon compte ne correspond pas au montant annoncé. 3afak"""
Réponse : {"categorie": "financier", "urgence": "moyenne", "sentiment": "neutre", "confiance": 0.89}

Message : """slt combien je dois encore? merci beaucoup pour votre aide. bghit jawab daba"""
Réponse : {"categorie": "financier", "urgence": "faible", "sentiment": "positif", "confiance": 0.82}

Message : """Salut, mon message concerne à la fois mes notes et mon paiement, je ne sais pas qui contacter."""
Réponse : {"categorie": "autre", "urgence": "moyenne", "sentiment": "neutre", "confiance": 0.86}

Message : """bonsoir, je tenais simpelment à remercier l'équipe pour son accueil cette semaine."""
Réponse : {"categorie": "autre", "urgence": "faible", "sentiment": "positif", "confiance": 0.95}

Message : """j'ai un problème, pouvez-vous m'aider? c'est urgent, merci de me répondre aujourd'hui. je suis vraimnt déçu par le manque de suivi."""
Réponse : {"categorie": "autre", "urgence": "elevee", "sentiment": "negatif", "confiance": 0.8}

À ton tour, avec le même format de réponse.

Message : """{message}"""

Réponse :
```

Les `confiance` des exemples sont des valeurs plausibles, pas des probabilités mesurées : elles montrent au modèle l'échelle attendue (0,8 en cas de léger doute, 0,95 sur un cas net).

## 4. Validation du format JSON avec Pydantic

Un LLM n'est pas un compilateur : même avec une consigne stricte, il peut encadrer le JSON de Markdown, ajouter une phrase, écrire `"élevée"` ou inventer une valeur. La chaîne de traitement comporte donc quatre étages.

### 4.1 Schéma strict

```python
class PredictionLLM(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    categorie: Literal["administratif", "pedagogique", "technique", "financier", "autre"]
    urgence: Literal["faible", "moyenne", "elevee"]
    sentiment: Literal["positif", "neutre", "negatif"]
    confiance: float = Field(ge=0.0, le=1.0)
```

- `Literal` interdit toute valeur hors liste : c'est la garantie demandée — la catégorie retournée est **forcément** l'une des cinq, donc routable vers un service existant.
- `extra="forbid"` rejette une clé supplémentaire : le contrat reste à quatre clés, un `"justification"` ajouté par le modèle fait échouer la validation.
- `ge=0.0, le=1.0` borne la confiance, pour qu'un seuil de tri humain reste interprétable.

### 4.2 Normalisation avant validation

Deux validateurs `mode="before"` absorbent les variations bénignes avant que `Literal` ne tranche :

- libellés : accents supprimés, casse et espaces normalisés, tirets convertis (`Élevée`, `elevee`, `high` → `elevee`) ;
- synonymes limités et explicites (`informatique` → `technique`, `finance` → `financier`), sans jamais élargir l'ensemble des valeurs possibles ;
- confiance : accepte `0.82`, `"0.82"`, `"82 %"`, `82` (pourcentage ramené entre 0 et 1), virgule décimale tolérée.

La normalisation reste volontairement fermée : une valeur inconnue (`critique`, `urgent`) n'est **pas** devinée, elle est rejetée. Mieux vaut une relance explicite qu'une catégorie inventée.

### 4.3 Extraction tolérante du JSON

`extraire_json` récupère le premier objet JSON exploitable :

1. blocs délimités par ```` ```json ```` s'ils existent ;
2. sinon, parcours du texte avec compteur d'accolades, en ignorant celles qui sont dans des chaînes (échappements gérés) — cela isole `{"...": "..."} ` même entouré de « Voici le résultat : » ;
3. `json.loads` sur chaque candidat jusqu'à en trouver un qui donne un dictionnaire.

Un JSON tronqué (`{"categorie": "autre", "urgence": "faible"`) ne produit aucun bloc équilibré : la réponse est rejetée proprement, sans exception non gérée.

### 4.4 Relance avec rappel de format

Si le parsing ou la validation échoue, une seconde tentative est envoyée avec le même message suivi de :

```text
Rappel : ta réponse précédente n'était pas exploitable. Réponds uniquement avec l'objet JSON demandé (clés "categorie", "urgence", "sentiment", "confiance"), sans texte, sans commentaire et sans balise Markdown.
```

`MAX_TENTATIVES = 2` : au-delà, le message est déclaré **non classé** et orienté vers le tri humain. On ne force jamais une valeur par défaut, qui masquerait une défaillance du modèle.

### 4.5 Ce qui est mesuré

L'évaluation ne se contente pas des métriques de classification ; elle mesure aussi la tenue du contrat :

- `taux_validation` : part des messages dont la réponse a été acceptée (après relance éventuelle) ;
- `taux_reussite_premier_essai` : part des messages valides du premier coup — indicateur direct de la qualité du prompt ;
- `tentatives_moyennes` : coût caché des relances (en appels et en tokens) ;
- `erreurs` : les dix premiers messages d'échec, pour diagnostiquer (valeur hors liste, JSON tronqué, etc.).

Les métriques de classification (accuracy, F1-macro) sont calculées sur les messages validés ; le nombre de non-classés est reporté à part, car un modèle qui refuse de répondre n'est pas équivalent à un modèle qui se trompe.

### 4.6 Limites de cette validation

- Pydantic valide la **forme**, pas le **fond** : un JSON parfaitement conforme peut contenir une catégorie fausse.
- Le contrat strict a un coût : un modèle bavard qui ajoute une clé est rejeté, donc relancé, donc plus cher.
- Le schéma ne protège pas contre une dérive de prompt (injection dans un message étudiant) : ici les messages sont du texte court, sans consigne système, mais ce point devrait être traité en production.

## 5. Paramètres d'appel

| Paramètre | Valeur | Raison |
| --- | --- | --- |
| `temperature` | `0.0` | sortie aussi déterministe que possible |
| `seed` | `42` | reproductibilité (meilleur effort côté fournisseur) |
| `response_format` | `{"type": "json_object"}` | JSON natif quand l'API le supporte |
| graines locales | `random.seed(42)`, générateurs par message | simulation reproductible |

En mode `api`, la graine n'est qu'une demande : le fournisseur ne garantit pas un déterminisme strict. Le seed local (42) est utilisé pour l'échantillonnage, la génération des imperfections simulées et l'ordre des appels.

## 6. Temps et coût mesurés

Pour chaque mode, le script enregistre :

- **latence** : moyenne, médiane, p95, minimum, maximum et total sur le jeu de test (relances incluses) ;
- **tokens** : moyenne d'entrée et de sortie par message — usage réel renvoyé par l'API, sinon estimation à ~4 caractères par token ;
- **coût pour 1 000 messages** : appliqué aux tarifs de référence `gpt-4o-mini`, `mistral-small` et `gpt-4o` (USD par million de tokens, ordres de grandeur publics), plus une estimation « modèle local » limitée à l'électricité du CPU (matériel déjà amorti).

Ces tarifs servent à dimensionner un budget, pas à facturer : ils doivent être revérifiés avant tout engagement.

## 7. Exécution

```bash
# Simulation hors ligne (aucune clé), zero-shot puis few-shot
python src/evaluate_llm.py

# Prompts rendus, pour vérifier ce document
python src/evaluate_llm.py --afficher-prompts

# Vraie API compatible OpenAI (clé requise)
export LLM_API_KEY=...        # ou OPENAI_API_KEY
python src/evaluate_llm.py --backend api --model gpt-4o-mini --limit 20
```

Sortie : `reports/metriques_llm.json`.

> **Important** : sans clé API, le backend par défaut est `simulation`, un répondeur local à base de règles qui imite le contrat JSON (avec imperfections volontaires). Les métriques produites décrivent ce simulateur, **pas un LLM réel** ; le fichier JSON le signale via `backend.est_simulation` et `backend.avertissement`. Le chemin `--backend api` exécute la même chaîne de parsing, de validation et de mesure, avec un vrai modèle.

> **Conséquence sur la comparaison zero-shot / few-shot** : le simulateur classe le message brut et ignore le prompt. Les deux modes obtiennent donc exactement les mêmes métriques de classification dans `reports/metriques_llm.json` ; seuls les tokens, la latence et le coût diffèrent. L'apport réel des exemples few-shot ne peut être mesuré qu'avec `--backend api`.
