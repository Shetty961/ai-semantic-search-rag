
import chromadb
from pathlib import Path

DB_PATH = Path(__file__).parent / "chroma_db"

# Connect to existing persistent database
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

# Access existing collection
collection = client.get_collection(
    name="ai_documents"
)

print("Connected to ChromaDB!")
print("Collection name:", collection.name)
print("Document count:", collection.count())

# Retrieve stored documents
results = collection.get(
    include=["documents", "metadatas"]
)

print("\nStored records:")

for doc_id, document, metadata in zip(
    results["ids"],
    results["documents"],
    results["metadatas"]
):
    print("\nID:", doc_id)
    print("Document:", document)
    print("Metadata:", metadata)
