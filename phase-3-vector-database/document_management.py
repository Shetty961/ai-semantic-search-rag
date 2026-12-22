
import chromadb
import ollama
from pathlib import Path

# Connect to ChromaDB
DB_PATH = Path(__file__).parent / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_collection(
    name="ai_documents"
)


# Generate embedding for a document
def generate_embedding(text):

    response = ollama.embed(
        model="nomic-embed-text",
        input="search_document: " + text
    )

    return response["embeddings"][0]


# Display collection count
def show_count():

    print("Collection count:", collection.count())


# 1. ADD DOCUMENT
print("\n--- ADD OPERATION ---")

new_document = "MongoDB is a NoSQL database."

collection.add(
    ids=["doc_8"],
    documents=[new_document],
    embeddings=[generate_embedding(new_document)],
    metadatas=[{"category": "database"}]
)

print("MongoDB document added!")
show_count()


# 2. UPDATE DOCUMENT
print("\n--- UPDATE OPERATION ---")

updated_document = (
    "MongoDB is a document-oriented NoSQL database "
    "used for flexible data storage."
)

collection.update(
    ids=["doc_8"],
    documents=[updated_document],
    embeddings=[generate_embedding(updated_document)],
    metadatas=[{"category": "database"}]
)

print("MongoDB document updated!")
show_count()


# 3. UPSERT DOCUMENT
print("\n--- UPSERT OPERATION ---")

upsert_document = (
    "MongoDB is a popular NoSQL database "
    "that stores data in flexible documents."
)

collection.upsert(
    ids=["doc_8"],
    documents=[upsert_document],
    embeddings=[generate_embedding(upsert_document)],
    metadatas=[{"category": "database"}]
)

print("MongoDB document upserted!")
show_count()


# 4. DELETE DOCUMENT
print("\n--- DELETE OPERATION ---")

collection.delete(
    ids=["doc_8"]
)

print("MongoDB document deleted!")
show_count()


# Verify deletion
print("\nRemaining document IDs:")

results = collection.get()

print(results["ids"])
