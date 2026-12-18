# Script de la vidéo de démonstration (EN), environ 5 min 30

Narration en anglais (langue conseillée par le guide du projet). Les indications 🖥️ et 🖱️ décrivent ce qu'il faut montrer à l'écran.

## ✅ Avant d'enregistrer (checklist)

- [ ] L'API est lancée sur 8001 : `/health` renvoie `"statut": "ok"`.
- [ ] Docker et n8n sont démarrés, et le workflow est **publié**.
- [ ] L'identifiant Google Sheets est reconnecté : le jeton expire après 7 jours.
- [ ] Gradio est ouvert sur `127.0.0.1:7860`.
- [ ] Ces onglets sont prêts :
  1. la présentation (`docs/presentation_projet.html`) ;
  2. Gradio ;
  3. le workflow n8n ;
  4. Google Sheets (« Historique » et « Validation humaine ») ;
  5. la boîte e-mail de test.
- [ ] Les feuilles Google Sheets sont vides ou propres, pour bien voir les nouvelles lignes.
- [ ] Aucune adresse e-mail personnelle n'est visible à l'écran. Si besoin, floutez-la au montage.

---

## 1. The problem (0:00 – 0:30)

🖥️ *Écran : diapositive de titre, puis diapositive « Le problème ».*

> "Hi, this is our project: automatic routing of student requests at EMSI.
> Every day, students send messages to a shared inbox: certificates, Wi-Fi problems, exam questions, tuition payments.
> These messages are very diverse: formal French, short text messages, typos, and even Moroccan Darija written in Latin letters, like *'salam, bghit attestation'*.
> Someone has to read each one and forward it to the right department."

---

## 2. The process before automation (0:30 – 1:00)

🖥️ *Écran : diapositive « Cadrage » (5 catégories et 5 services).*

> "Today this is fully manual. A staff member opens each message, guesses what it's about, judges how urgent it is, and forwards it by email to one of five departments: administration, teaching, IT support, finance, or 'other'.
> It takes a few minutes per message, there's no consistent priority, and a wrong forward goes unnoticed. Meanwhile, a blocked student is waiting."

---

## 3. The solution and how it works (1:00 – 2:00)

🖥️ *Écran : diapositive « Architecture », puis le canevas n8n en survolant les nœuds.*

> "Our solution has three parts.
> **First, the AI model.** We compared three approaches on the same test set: a TF-IDF baseline, a Large Language Model with prompting, and **CamemBERT**, a French language model that we fine-tuned on 350 labelled messages. CamemBERT won, with a macro-F1 of 0.876. It runs locally, in about 40 milliseconds, at no cost.
> It's served by a **FastAPI** endpoint that returns the category, urgency, sentiment, and, most importantly, a **confidence score**.
>
> **Second, the orchestration, in n8n.** The workflow receives the request, calls the API, and checks that the answer is valid. Then it applies one key rule: **if confidence is at least 0.70, the request is routed automatically**. The right department gets an email, and the request is logged in Google Sheets.
>
> **Third, the human in the loop.** If confidence is below 0.70, the answer is invalid, or the API is down, the request goes to a human validation queue with the reason. Nothing is ever lost."

---

## 4. A real execution (2:00 – 3:00)

🖥️ *Écran : Gradio.*

> "Let's run it live. I type: *'Bonjour, je n'arrive pas à me connecter au wifi de l'école, c'est urgent.'*"

🖱️ *Clic sur **Envoyer** : la carte verte apparaît.*

> "Green card: routed automatically to **IT support**, with confidence 0.72, above the 0.70 threshold, and priority **P1**, because the student said it's urgent."

🖥️ *Écran : n8n → Executions, ouvrir la dernière exécution, montrer le chemin vert.*

> "In n8n we can follow the exact path: API call, validity check, threshold, switch to IT."

🖥️ *Écran : boîte e-mail, puis Google Sheets « Historique ».*

> "IT support received the email, and the request is logged in the History sheet, with the model, the confidence and the priority."

🖥️ *Retour à Gradio : taper « merci beaucoup pour votre aide, bonne continuation ».*

> "Now a vague message: *'thank you for your help'*. Orange card: confidence is only 0.35. No department is notified. Instead, it goes to the **human validation** sheet, with the reason *'confiance insuffisante'*."

---

## 5. Results and benefits (3:00 – 4:00)

🖥️ *Écran : diapositive « Le seuil de 0,70 filtre toutes les erreurs », puis la diapositive « Comparaison ».*

> "Why 0.70? We checked it on 75 test messages the model had never seen.
> **51 messages were above the threshold, and all 51 were correct.** The model's 6 errors were all below 0.70, so they would have gone to a human.
> In other words, about two thirds of requests are routed automatically, **with zero routing errors**, and the doubtful third is reviewed by a person.
>
> The benefits: a request is handled in about two seconds instead of several minutes. Priorities are applied consistently. Every decision is traced. And the student data never leaves the school, because the model runs locally."

---

## 6. A limit and a failure case (4:00 – 5:00)

🖥️ *Écran : terminal de l'API → **Ctrl + C** pour l'arrêter. Retour à Gradio, envoyer un message.*

> "Now let's break something. I stop the API completely, and send a new request."

🖥️ *La carte orange apparaît, puis Google Sheets « Validation humaine ».*

> "The request is **not lost**: n8n detects that the API is unavailable and puts it in the human queue, with the reason *'API unavailable'*. A staff member can handle it while the service is restarted."

🖥️ *Écran : diapositive « Limites et perspectives ».*

> "We also want to be honest about our limits.
> Our dataset is **synthetic**, because we had no access to real student messages for privacy reasons. The test set is small, only 75 messages.
> The LLM was evaluated with a **simulator**, since we had no API key.
> And the 0.70 threshold was validated on test data, not yet on real traffic. The human validation sheet is exactly what will let us recalibrate it and retrain the model over time."

---

## 7. Closing (5:00 – 5:20)

🖥️ *Écran : diapositive de conclusion.*

> "To sum up: the machine handles the clear cases, humans keep control of the ambiguous ones, and every decision is traced. Thank you for watching."

---

## 🎙️ Conseils

- **Rythme :** parlez lentement. Ce texte fait environ 750 mots, soit 5 min 30 à vitesse calme.
- **Pour ne pas lire à voix haute :** gardez le script sur un deuxième écran ou sur un téléphone.
- **Enregistrement :** **OBS Studio** (gratuit), ou **Win + Alt + R** avec la Xbox Game Bar de Windows. Faites un essai de 10 secondes pour vérifier le micro.
- **Montage :** coupez les temps d'attente (la première prédiction peut prendre 2 à 3 secondes).
- **Publication :** sur YouTube en **non répertorié**, ou sur Google Drive avec « Tous les utilisateurs disposant du lien ». Collez ensuite ce lien dans le champ **5B.1**.
- **Champ 5B.3 :** vous pouvez cocher les 6 éléments, puisque le script les couvre tous.
