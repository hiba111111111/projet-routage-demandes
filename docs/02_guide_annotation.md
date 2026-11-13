# Guide d'annotation du corpus

Ce guide définit les conventions d'annotation des messages étudiants utilisées pour construire le corpus de référence. Il doit être appliqué de manière identique par tous les annotateurs afin de garantir la cohérence des étiquettes.

Chaque message reçoit **trois étiquettes** : sa catégorie (routage), son urgence et son sentiment.

> Règle générale : on annote le message tel qu'il est écrit, sans supposer d'informations absentes. On s'appuie sur l'**intention principale** exprimée, pas sur le vocabulaire employé.

---

## 1. Catégories et services destinataires

| Catégorie | Service | Périmètre |
| --- | --- | --- |
| `administratif` | Service Scolarité | Inscription, scolarité, documents officiels, dossiers étudiants, stages et PFE. |
| `pedagogique` | Service pédagogique | Enseignements, notes, examens, emplois du temps, encadrement académique. |
| `technique` | Informatique | Accès aux systèmes, réseau, comptes, plateformes, matériel informatique. |
| `financier` | Service financier | Frais de scolarité, paiements, échéanciers, bourses, remboursements. |
| `autre` | tri humain | Demandes hors périmètre, trop vagues ou réellement ambiguës. |

### 1.1 `administratif` — Service Scolarité

Tout ce qui relève du statut de l'étudiant et de ses documents : inscription et réinscription, attestations (scolarité, inscription, réussite), relevés de notes officiels, carte étudiante, duplicata, dossier et pièces justificatives, conventions de stage, dossiers de PFE, calendrier des soutenances, certificats, documents pour visa ou bourse d'études.

**Sont rattachées à `administratif` les demandes de stage et de PFE** (convention, signature, dépôt de dossier, encadrant académique, dates de soutenance), même si le message mentionne un enseignant ou un module.

### 1.2 `pedagogique` — Service pédagogique

Tout ce qui relève de l'enseignement et de l'évaluation : contenu de cours, progression, emploi du temps et changements de groupe, absence d'enseignant, notes et corrections, consultation de copie, recours, rattrapages, dates d'examens, supports de cours, difficultés de compréhension d'un module.

### 1.3 `technique` — Informatique

Tout ce qui relève des outils et systèmes : connexion Wi-Fi, accès au réseau, comptes et mots de passe (portail, e-mail institutionnel, plateforme e-learning), VPN, salles informatiques, postes de travail, imprimantes, projecteurs, logiciels et licences, bugs de plateforme.

### 1.4 `financier` — Service financier

Tout ce qui relève de l'argent : frais de scolarité, modalités et échéances de paiement, reçus et quittances, échéanciers, pénalités de retard, bourses et aides, remboursements, virements, attestation de paiement.

### 1.5 `autre` — tri humain

Messages qui ne peuvent pas être routés de façon fiable : demande hors périmètre de l'école, sollicitation commerciale ou partenariat, message trop vague pour identifier une intention, ou message qui mélange plusieurs intentions contradictoires sans dominante claire. Ces messages sont transmis à un opérateur humain.

---

## 2. Règles d'arbitrage

1. **Intention principale, pas sujet mentionné.** On identifie ce que l'étudiant cherche à obtenir, pas les mots qu'il emploie. Exemple : « Je n'arrive pas à payer mes frais en ligne, le site plante » → l'intention est le paiement → `financier`, même si le mot « site » évoque la technique.
2. **Une seule catégorie par message.** En cas de demandes multiples, on retient celle qui conditionne les autres (celle sans laquelle la démarche ne peut pas aboutir). Si aucune ne domine clairement → `autre`.
3. **Stage et PFE → `administratif`.** Convention, dépôt, signature, dates de soutenance, dossier de PFE : toujours `administratif`.
4. **Doute réel → `autre`.** Le doute doit être réel, pas une simple imprécision de formulation : si l'intention reste identifiable malgré des fautes, abréviations ou un mélange de langues, on annote normalement.
5. **Langue indifférente.** Un message en darija, en arabizi ou mélangé français/darija est annoté avec les mêmes règles qu'un message en français.
6. **Pas d'inférence.** On n'ajoute pas de catégorie au motif qu'un problème « va probablement » concerner un autre service.

---

## 3. Urgence

L'urgence décrit la contrainte de **temps** et l'existence d'un **blocage** — jamais le ton du message.

| Niveau | Définition | Indices typiques |
| --- | --- | --- |
| `faible` | Aucune contrainte de temps, simple demande d'information, démarche anticipée. | « pour information », « quand vous aurez le temps », demande générale sans date. |
| `moyenne` | Échéance proche mais non immédiate, ou gêne sans blocage total. | « cette semaine », « avant la fin du mois », démarche en cours mais ralentie. |
| `elevee` | Échéance imminente **ou** situation bloquante empêchant l'étudiant d'avancer. | « demain », « aujourd'hui », examen ou soutenance imminent(e), compte bloqué, inscription impossible, accès totalement indisponible. |

Règles pratiques :

- Une **échéance datée à moins de 48 h** ou un **examen / soutenance imminent** → `elevee`.
- Un **blocage complet** (impossible de se connecter, de s'inscrire, de déposer un document avant la date limite) → `elevee`, même sans date explicite.
- Une **échéance à quelques jours ou semaines** sans blocage → `moyenne`.
- Une **demande d'information sans conséquence immédiate** → `faible`.
- Le ton agressif ou pressé n'augmente pas l'urgence à lui seul : « c'est inadmissible » sans échéance ni blocage reste au niveau correspondant au fond.

---

## 4. Sentiment

Le sentiment décrit le **ton émotionnel** du message envers l'école ou le service — jamais le caractère plus ou moins problématique de la demande.

| Classe | Définition | Indices typiques |
| --- | --- | --- |
| `positif` | Ton cordial, reconnaissant, coopératif. | remerciements, félicitations, formule de politesse chaleureuse. |
| `neutre` | Ton factuel, administratif, sans charge émotionnelle. | demande directe, description sobre, politesse standard. |
| `negatif` | Ton mécontent, agacé, déçu, accusateur. | reproches, exaspération, « aucune réponse », « inadmissible », majuscules insistantes. |

Règles pratiques :

- Une simple formule de politesse (« Bonjour », « Merci d'avance », « Cordialement ») ne rend pas un message `positif` : c'est le ton d'ensemble qui compte.
- Un message qui signale un problème sans reproche reste `neutre` ; il devient `negatif` s'il exprime un mécontentement envers l'école ou le service.
- Un remerciement associé à une critique reste `negatif` si le mécontentement domine, `positif` s'il ne s'agit que d'une réserve mineure.

---

## 5. Exemples annotés

### 5.1 `administratif` — Service Scolarité

| Texte | Catégorie | Urgence | Sentiment |
| --- | --- | --- | --- |
| « Bonjour, je souhaiterais obtenir une attestation de scolarité pour mon dossier de visa. Je passerai au bureau la semaine prochaine. » | `administratif` | `faible` | `neutre` |
| « bsr, bghit attestation de scolarité svp, 3ndi rendez-vous consulat vendredi » | `administratif` | `elevee` | `neutre` |

### 5.2 `pedagogique` — Service pédagogique

| Texte | Catégorie | Urgence | Sentiment |
| --- | --- | --- | --- |
| « Bonjour, pourriez-vous m'indiquer la date de l'examen de rattrapage du module Base de données ? » | `pedagogique` | `faible` | `neutre` |
| « slt, mon prof de Java n'est pas venu depuis 2 semaines et personne ne répond, c'est inadmissible, on a l'examen bientôt » | `pedagogique` | `elevee` | `negatif` |

### 5.3 `technique` — Informatique

| Texte | Catégorie | Urgence | Sentiment |
| --- | --- | --- | --- |
| « Bonjour, mon mot de passe du portail étudiant ne fonctionne plus depuis ce matin, je ne peux pas consulter mon emploi du temps. » | `technique` | `elevee` | `neutre` |
| « wifi makaykhdemch f bloc B, 3afak choufou m3ana » | `technique` | `moyenne` | `neutre` |

### 5.4 `financier` — Service financier

| Texte | Catégorie | Urgence | Sentiment |
| --- | --- | --- | --- |
| « Bonjour, je voudrais connaître le montant restant à payer sur mes frais de scolarité de cette année. » | `financier` | `faible` | `neutre` |
| « Bonjour, j'ai payé mes frais le [DATE] mais je n'ai toujours pas reçu le reçu, pouvez-vous vérifier ? » | `financier` | `moyenne` | `neutre` |

### 5.5 `autre` — tri humain

| Texte | Catégorie | Urgence | Sentiment |
| --- | --- | --- | --- |
| « Bonjour, je voudrais savoir s'il est possible de visiter l'école avec mon frère qui envisage de s'inscrire l'année prochaine. » | `autre` | `faible` | `neutre` |
| « Bonjour, j'ai une question par rapport à mon dossier, pouvez-vous me dire à qui m'adresser ? » | `autre` | `moyenne` | `neutre` |

---

## 6. Checklist avant validation

- [ ] Une seule catégorie, choisie sur l'intention principale.
- [ ] Stage / PFE classés en `administratif`.
- [ ] Doute réel exclusivement traité par `autre`.
- [ ] Urgence fondée sur l'échéance et le blocage, pas sur le ton.
- [ ] Sentiment fondé sur le ton, pas sur la gravité du problème.
- [ ] Texte conservé tel quel, sans correction orthographique.
