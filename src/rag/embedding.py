import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

from rag.chunking import chunk_documents

load_dotenv() # para que lea el .env

embed_client = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
EMBED_MODEL = "gemini-embedding-001"

def embed_texts(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    vectors = []
    # batch para no saturar la api
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = embed_client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


if __name__ == "__main__":
    from chunking import chunk_documents

    chunks = chunk_documents()

    vectors = embed_texts([c["text"] for c in chunks])
    print(f"{len(vectors)} vectores de {len(vectors[0])} dimensiones")