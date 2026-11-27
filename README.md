# Internship & Career Guidance RAG Assistant

A Python command-line assistant that answers questions about internships, applications, and professional development using a **Retrieval-Augmented Generation (RAG)** pipeline.

Instead of relying only on a language model's general knowledge, the application retrieves relevant passages from a local document corpus and supplies them as context to the language model before generating an answer.

## Overview

The project brings together:

- **Document retrieval:** semantic similarity search over indexed text chunks.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face.
- **Vector database:** Pinecone.
- **LLM inference:** Llama 3.1 8B Instant through the Groq API.
- **Interface:** a simple interactive command-line chat loop.

The corpus contains **35 text documents** covering topics such as internship applications, CVs, interviews, technical and soft skills, and career preparation.

## How it works

### 1. Ingestion and indexing

Run `ingest.py` to:

1. Load the `.txt` files from the `corpus/` directory.
2. Split the documents into overlapping chunks (1,000 characters with a 200-character overlap).
3. Generate 384-dimensional embeddings with `all-MiniLM-L6-v2`.
4. Create the Pinecone index if it does not already exist.
5. Store the document chunks and their embeddings in Pinecone.

The Pinecone index is configured with **cosine similarity**. The current configuration uses the index name `rag-index` and the AWS `us-east-1` region.

### 2. Question answering

Run `app.py` to start the interactive assistant. For each question, the application:

1. Converts the question into an embedding.
2. Retrieves the **three most relevant chunks** from Pinecone.
3. Adds the retrieved text to the prompt as context.
4. Sends the prompt to Groq's API using the `llama-3.1-8b-instant` model.
5. Prints the generated answer in the terminal.

The prompt instructs the model to answer using the retrieved context.

## Architecture

```text
                  INGESTION
                      |
                      v
             Text files in corpus/
                      |
                      v
              Load and split text
                      |
                      v
             Hugging Face embeddings
             all-MiniLM-L6-v2 (384D)
                      |
                      v
                Pinecone index
                      |
                      |
                  QUERY TIME
                      |
                      v
               User's question
                      |
                      v
             Embed question and search
                      |
                      v
          Retrieve top 3 relevant chunks
                      |
                      v
          Build context + question prompt
                      |
                      v
             Groq API / Llama 3.1
                      |
                      v
                Generated answer
```

## Project structure

```text
rag-document-question-answering/
├── app.py              # Interactive command-line RAG assistant
├── ingest.py           # Loads, chunks, embeds, and indexes documents
├── corpus/             # 35 source text documents
├── requirements.txt    # Python dependencies
├── .env.example        # Template for required environment variables
├── .gitignore
└── README.md
```

## Tech stack

| Component | Technology |
|---|---|
| Language | Python |
| RAG orchestration and document loading | LangChain |
| Embedding model | Hugging Face Sentence Transformers |
| Vector database | Pinecone |
| Language model | Llama 3.1 8B Instant |
| LLM API provider | Groq |
| Environment configuration | python-dotenv |

## Getting started

### Prerequisites

Before running the project, make sure you have:

- Python 3.10 or newer.
- A [Pinecone](https://www.pinecone.io/) account and API key.
- A [Groq](https://console.groq.com/) API key.
- An internet connection for API access and the initial embedding-model download.

### 1. Clone the repository

```bash
git clone https://github.com/hajjamabderrahmane/rag-document-question-answering.git
cd rag-document-question-answering
```

### 2. Create and activate a virtual environment

**Windows (Command Prompt):**

```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure API keys

Copy `.env.example` to a new file named `.env`:

**Windows (Command Prompt):**

```cmd
copy .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Open `.env` and replace the placeholders with your own credentials:

```env
PINECONE_API_KEY=your_pinecone_api_key
GROQ_API_KEY=your_groq_api_key
```

Keep your real `.env` file private. Never commit API keys or other credentials to GitHub.

### 5. Index the corpus

Make sure the Pinecone API key is configured, then run:

```bash
python ingest.py
```

This loads the documents from `corpus/`, creates the Pinecone index if needed, and uploads the embedded chunks.

### 6. Start the assistant

```bash
python app.py
```

Enter a question in the terminal. Type `exit` or `quit` to stop the application.

## Configuration notes

The current implementation defines the following settings in the Python files:

- Pinecone index: `rag-index`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: `384`
- Similarity metric: `cosine`
- Chunk size: `1000` characters
- Chunk overlap: `200` characters
- Retrieved chunks per question: `3`
- Groq model: `llama-3.1-8b-instant`

If you change the embedding model or its vector dimension, make sure the Pinecone index configuration matches.

## Notes and limitations

- This is a command-line prototype; it does not currently include a web interface.
- Pinecone and Groq credentials are required to run the full pipeline.
- The first run may take longer because the embedding model needs to be downloaded.
- The quality of retrieved context and generated answers depends on the content and coverage of the corpus.
- The corpus should contain only documents you are permitted to share and publish.

## License

No license has been specified for this repository yet.
