from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
import os

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Connect to ChromaDB
client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_or_create_collection(name="module4_text")
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def ask_question(query):
    # Step 1: Convert question to embedding
    query_embedding = model.encode(query).tolist()
    
    # Step 2: Retrieve top 3 relevant pages
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    
    # Step 3: Combine retrieved text as context
    context = ""
    for i, doc in enumerate(results['documents'][0]):
        page_num = results['metadatas'][0][i]['page_number']
        context += f"[Page {page_num}]:\n{doc}\n\n"
    
    # Step 4: Send context + question to Ollama
    prompt = f"""You are a helpful assistant. Answer the question based ONLY on the context provided below.
If the answer is not in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {query}

Answer:"""

response = groq_client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{'role': 'user', 'content': prompt}]
)

return response.choices[0].message.content, results['metadatas'][0]

# --- Test it ---
print("RAG System Ready! Ask questions about your PDF.\n")
print("Type 'quit' to exit\n")

while True:
    question = input("Your question: ")
    if question.lower() == 'quit':
        break
    
    print("\nThinking...\n")
    answer, sources = ask_question(question)
    
    print(f"Answer: {answer}")
    print(f"\nSources used: Pages {[s['page_number'] for s in sources]}\n")
    print("-" * 50 + "\n")