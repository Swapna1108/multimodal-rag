from sentence_transformers import SentenceTransformer
import chromadb

# Load the same model we used to build the index
model = SentenceTransformer('all-MiniLM-L6-v2')

# Connect to the same database we created
client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_or_create_collection(name="module4_text")

# --- Ask a question ---
query = "What is this module about?"  # change this to test other questions later

query_embedding = model.encode(query).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3  # get the top 3 most relevant pages
)

print(f"Query: {query}\n")
print("Top matching pages:\n")

for i, doc in enumerate(results['documents'][0]):
    page_num = results['metadatas'][0][i]['page_number']
    print(f"--- Match {i+1} (Page {page_num}) ---")
    print(doc[:300])  # print first 300 characters
    print()