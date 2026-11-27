# 🤖 Documentation RAG — Chatbot IA

> Système de Retrieval-Augmented Generation pour un chatbot spécialisé en stages et orientation professionnelle.

---

## 📋 Table des matières

- [Introduction](#introduction)
- [Structure du projet](#structure-du-projet)
- [Corpus documentaire](#corpus-documentaire)
- [Base vectorielle](#base-vectorielle)
- [Modèle d'embedding](#modèle-dembedding)
- [Processus d'indexation](#processus-dindexation)
- [Fonctionnement du chatbot](#fonctionnement-du-chatbot)
- [Architecture RAG](#architecture-rag)
- [Tests](#tests)
- [Conclusion](#conclusion)

---

## Introduction

Ce projet implémente un système **RAG (Retrieval-Augmented Generation)** afin d'améliorer la qualité des réponses d'un chatbot. Le système combine :

- 🗄️ Une base vectorielle **Pinecone**
- 🔢 Des embeddings **Hugging Face**
- 🧠 Un modèle LLM via **Groq**
- 📚 Un corpus documentaire spécialisé

Le chatbot récupère les documents les plus pertinents **avant** de générer une réponse, ce qui réduit les hallucinations et améliore la précision.

---

## Structure du projet

```
project/
│
├── app.py               # Gestion des interactions utilisateur
├── ingest.py            # Indexation des documents dans Pinecone
├── corpus/              # Documents texte spécialisés (35 fichiers)
├── requirements.txt     # Dépendances Python
└── .env                 # Variables d'environnement (clés API)
```

---

## Corpus documentaire

Le dossier `corpus/` contient **35 fichiers texte** liés au domaine des stages, compétences professionnelles et préparation carrière.

### Exemples de documents

| Fichier | Contenu |
|---|---|
| `candidature_spontanee.txt` | Rédiger une candidature spontanée |
| `cv_etudiant.txt` | Conseils CV pour étudiants |
| `entretien_stage.txt` | Préparer un entretien de stage |
| `lettre_motivation.txt` | Rédiger une lettre de motivation |
| `stage_data_science.txt` | Stages en Data Science |
| `stage_ia.txt` | Stages en Intelligence Artificielle |
| `github_portfolio.txt` | Construire un portfolio GitHub |
| `linkedin_stage.txt` | Optimiser son profil LinkedIn |
| `rapport_stage.txt` | Rédiger un rapport de stage |
| `travail_equipe.txt` | Compétences en travail d'équipe |

### Thèmes couverts

- 📄 Stages & candidatures
- 🎤 Entretiens professionnels
- 📝 CV & lettres de motivation
- 💻 Compétences techniques
- 🤝 Soft skills
- 🌐 Domaines informatiques (IA, Data Science…)
- 🎯 Préparation professionnelle

---

## Base vectorielle

Le projet utilise [**Pinecone**](https://www.pinecone.io) comme base vectorielle.

### Rôle de Pinecone

- Stockage des embeddings
- Recherche par similarité cosinus
- Récupération rapide des documents pertinents

### Configuration

```python
INDEX_NAME = "rag-index"
dimension  = 384
metric     = "cosine"
```

---

## Modèle d'embedding

```
sentence-transformers/all-MiniLM-L6-v2
```

Ce modèle transforme les textes en vecteurs numériques de **dimension 384**.

### Pourquoi ce modèle ?

| Critère | Détail |
|---|---|
| 💸 Coût | Gratuit |
| ⚡ Vitesse | Rapide |
| 🪶 Taille | Léger |
| 🎯 Qualité | Bonne qualité sémantique |
| 🔗 Compatibilité | Compatible Pinecone (dim. 384) |

---

## Processus d'indexation

Le fichier `ingest.py` permet d'indexer automatiquement les documents en 4 étapes.

### 1. Chargement des documents

```python
loader = DirectoryLoader(
    "corpus",
    glob="**/*.txt"
)
```

### 2. Découpage en chunks

```python
RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
```

Chaque document est divisé en petits segments pour améliorer la recherche sémantique.

### 3. Génération des embeddings

```python
HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

### 4. Stockage dans Pinecone

```python
PineconeVectorStore.from_documents()
```

> ✅ Après l'exécution de `ingest.py`, tous les documents sont indexés dans la base vectorielle.

---

## Fonctionnement du chatbot

Le fichier `app.py` gère les interactions utilisateur selon ce pipeline :

### 1. Réception de la question
L'utilisateur pose une question en langage naturel.

### 2. Recherche vectorielle

```python
docs = vectorstore.similarity_search(question, k=3)
```

Le système récupère les **3 chunks les plus pertinents**.

### 3. Construction du contexte
Les documents récupérés sont injectés dans le prompt envoyé au LLM.

### 4. Génération de réponse

Le modèle utilisé est **`llama-3.1-8b-instant`** via l'API [Groq](https://groq.com).

---

## Architecture RAG

```
Utilisateur
     │
     ▼
  Question
     │
     ▼
Embedding Question
(all-MiniLM-L6-v2)
     │
     ▼
Pinecone Similarity Search
     │
     ▼
Récupération des chunks (k=3)
     │
     ▼
Prompt augmenté (contexte + question)
     │
     ▼
LLM — Groq / Llama 3.1 8B
     │
     ▼
  Réponse finale
```

---

## Tests

Le chatbot a été testé avec plusieurs questions représentatives.

### Questions testées

- *Comment préparer un entretien de stage ?*
- *Quelles sont les compétences soft skills importantes ?*
- *Comment rédiger une lettre de motivation ?*
- *Quelle est la différence entre stage PFE et stage d'initiation ?*
- *Comment améliorer son profil LinkedIn ?*

### Résultats observés

| Critère | Sans RAG | Avec RAG |
|---|---|---|
| Précision | ❌ Générique | ✅ Précise |
| Hallucinations | ⚠️ Fréquentes | ✅ Réduites |
| Contextualisation | ❌ Absente | ✅ Basée sur le corpus |
| Pertinence | ❌ Faible | ✅ Élevée |

---

## Conclusion

L'intégration du système RAG avec **Pinecone** et **Hugging Face** a permis d'améliorer significativement les performances du chatbot.

Grâce à l'indexation de **35 documents spécialisés**, le chatbot peut répondre efficacement aux questions liées aux stages et à l'orientation professionnelle, avec moins d'hallucinations et plus de pertinence contextuelle.

---

## ⚙️ Installation

```bash
# Cloner le projet
git clone <repo-url>
cd project

# Installer les dépendances
pip install -r requirements.txt

# Configurer les variables d'environnement
cp .env.example .env
# Renseigner PINECONE_API_KEY et GROQ_API_KEY dans .env

# Indexer les documents
python ingest.py

# Lancer le chatbot
python app.py
```

---

*Projet RAG — Chatbot IA spécialisé en stages et orientation professionnelle.*
