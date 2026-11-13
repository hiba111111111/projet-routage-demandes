# Cadrage du projet

## 1. Objet

Classification et routage automatique de demandes étudiantes (EMSI) par NLP : chaque message reçu est classé puis orienté vers le service compétent.

## 2. Catégories et routage

Quatre catégories plus une classe de repli :

| Catégorie | Service destinataire |
| --- | --- |
| `administratif` | Service Scolarité |
| `pedagogique` | Service pédagogique |
| `technique` | Informatique |
| `financier` | Service financier |
| `autre` | tri humain |

Les demandes de stage / PFE sont rattachées à `administratif`.

## 3. Variables cibles

- **Urgence** : 3 niveaux — `faible`, `moyenne`, `élevée`.
- **Sentiment** : 3 classes — `positif`, `neutre`, `négatif`.

## 4. Corpus cible

- 500 messages au total.
- Répartition par classe : 145 `administratif`, 130 `pedagogique`, 110 `technique`, 75 `financier`, 40 `autre`.
- Split : 70 % entraînement / 15 % validation / 15 % test, stratifié, graine `42`.

## 5. Langues

Français majoritaire, avec du darija / arabizi ponctuel.

## 6. Règles d'arbitrage

- On annote l'**intention principale** du message, et non son sujet.
- **Urgence** = temps et blocage.
- **Sentiment** = ton du message.
- En cas de doute réel, la demande est classée en `autre`.
