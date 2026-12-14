from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re
from pathlib import Path
UPLOADS_DIR = Path(__file__).parent.parent / "uploads"

# reader = PdfReader("../uploads/Datwarehouse Fundamentos Basicos(1).pdf")

# Print total pages
# Extract text from all pages
def load_pdf(path: Path) -> str:
    reader = PdfReader(path)
    # Une TODAS las páginas, no solo la última
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)      # varios espacios → uno
    text = re.sub(r"\n{3,}", "\n\n", text)   # muchas líneas vacías → una
    return text.strip()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,  # target chunk size (characters)
    chunk_overlap=170,  # overlap between adjacent chunks (characters)
)


def chunk_documents(folder: Path = UPLOADS_DIR) -> list[dict]:
    all_chunks = []
    for path in sorted(folder.glob("*.pdf")):
        text = clean_text(load_pdf(path))
        for i, chunk in enumerate(splitter.split_text(text)):
            all_chunks.append({
                "source": path.name,
                "chunk_index": i,
                "text": chunk,
            })
    return all_chunks


# Solo se ejecuta si corres este archivo directamente, no al importarlo
if __name__ == "__main__":
    chunks = chunk_documents()
    print(f"Total chunks: {len(chunks)}")
    for c in chunks[:3]:
        print(f"\n--- {c['source']} #{c['chunk_index']} ({len(c['text'])} caracteres) ---")
        print(c["text"][:300])