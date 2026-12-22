
import ollama
import chromadb
from pathlib import Path

# Database location
DB_PATH = Path(__file__).parent / "chroma_db"

# Connect to persistent ChromaDB
client = chromadb.PersistentClient(path=str(DB_PATH))

# Access existing collection
collection = client.get_collection(
    name="ai_documents"
)

# Generate query embedding
def generate_query_embedding(query):

    response = ollama.embed(
        model="nomic-embed-text",
        input="search_query: " + query
    )

    return response["embeddings"][0]


# Semantic search
def semantic_search(query, top_k=3):

    query_embedding = generate_query_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where={"category": "database"},
        include=["documents", "distances", "metadatas"]
    )

    return results


# Main program
print("Documents in collection:", collection.count())

query = input("\nEnter your search query: ")

results = semantic_search(query, top_k=3)

print("\nTop search results:\n")

for rank, (document, distance, metadata) in enumerate(
    zip(
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0]
    ),
    start=1
):

    similarity = 1 - distance

    print(f"Rank: {rank}")
    print(f"Document: {document}")
    print(f"Distance: {distance:.4f}")
    print(f"Similarity: {similarity:.4f}")
    print(f"Metadata: {metadata}")
    print("-" * 60)
