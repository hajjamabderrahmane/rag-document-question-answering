import os
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings

from openai import OpenAI

# ----------------------
# Load environment
# ----------------------
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

INDEX_NAME = "rag-index"

# ----------------------
# Init Pinecone
# ----------------------
pc = Pinecone(api_key=PINECONE_API_KEY)

# ----------------------
# Embeddings (SAME as ingest.py)
# ----------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------
# Connect to vector DB
# ----------------------
vectorstore = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings
)

# ----------------------
# Groq LLM (FREE)
# ----------------------
client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

# ----------------------
# Chat function
# ----------------------
def ask(question):

    # 1. Retrieve relevant docs
    docs = vectorstore.similarity_search(question, k=3)

    # print("\n--- RETRIEVED DOCS ---")
    # for doc in docs:
    #     print(doc.page_content)
    #     print("-" * 50)
    
    context = "\n\n".join([doc.page_content for doc in docs])

    # 2. Create prompt
    prompt = f"""
You are a helpful assistant.
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}

Answer clearly:
"""

    # 3. Get AI response
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


# ----------------------
# Chat loop
# ----------------------
print("🤖 RAG Chatbot ready! Type 'exit' to quit")

while True:
    q = input("\nYou: ")

    if q.lower() in ["exit", "quit"]:
        break

    answer = ask(q)

    print("\nBot:", answer)