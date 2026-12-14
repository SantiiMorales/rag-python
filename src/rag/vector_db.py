import chromadb
from rag.embedding import embed_texts, embed_query
from pathlib import Path
from rag.chunking import chunk_documents

CHROMA_DIR = Path(__file__).parent.parent / "chroma_db" 
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

collection = chroma_client.get_or_create_collection(name="coleccion_base")

def index_documents(): #rag pipeline
    chunks = chunk_documents()
    if not chunks:
        print("No se encontraron documentos para indexar.")
        return

    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts)

    collection.upsert(
        ids = [f"{c['source']}-{c['chunk_index']}" for c in chunks],
        documents = texts,
        embeddings = vectors,
        metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks],
    )
    print(f"{len(chunks)} documentos indexados en la colección 'coleccion_base'.")

#indexacion de querys
def search(question: str, top_k: int = 4) -> list[dict]:
    results = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=top_k,
    )

    return [
        {"text": doc, "source": meta["source"], "distance": dist}
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]

# collection.add(
#     ids=[f"dwh{i}" for i in range(10)],
#     embeddings=vectors,  # lista con tus 10 vectores
#     metadatas=[{"source": "doc1", "chunk": i} for i in range(10)],
# )