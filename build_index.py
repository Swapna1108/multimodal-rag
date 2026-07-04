import fitz
from sentence_transformers import SentenceTransformer
import chromadb

# --- Step A: Extract text from PDF, page by page ---
pdf_path = "data/BCS601-module-4-pdf.pdf"
doc = fitz.open(pdf_path)

pages_text = []
for page_num in range(len(doc)):
    text = doc[page_num].get_text()
    if text.strip():  # skip empty pages
        pages_text.append({
            "page_number": page_num + 1,
            "text": text
        })

print(f"Extracted text from {len(pages_text)} pages")

# --- Step B: Load the embedding model ---
print("Loading embedding model... (this may take a minute the first time)")
model = SentenceTransformer('all-MiniLM-L6-v2')

# --- Step C: Set up ChromaDB to store our embeddings ---
client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_or_create_collection(name="module4_text")

# --- Step D: Generate embeddings and store them ---
for page in pages_text:
    embedding = model.encode(page["text"]).tolist()
    
    collection.add(
        ids=[f"page_{page['page_number']}"],
        embeddings=[embedding],
        documents=[page["text"]],
        metadatas=[{"page_number": page["page_number"]}]
    )

print(f"\nStored {len(pages_text)} pages into ChromaDB successfully!")