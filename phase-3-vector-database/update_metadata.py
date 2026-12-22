
import chromadb
from pathlib import Path

DB_PATH = Path(__file__).parent / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_collection(
    name="ai_documents"
)

# Assign meaningful categories to existing documents
ids = [
    "doc_0",
    "doc_1",
    "doc_2",
    "doc_3",
    "doc_4",
    "doc_5",
    "doc_6",
    "doc_7"
]

metadatas = [
    {"category": "framework"},
    {"category": "database"},
    {"category": "devops"},
    {"category": "machine_learning"},
    {"category": "devops"},
    {"category": "ai"},
    {"category": "framework"},
    {"category": "database"}
]

collection.update(
    ids=ids,
    metadatas=metadatas
)

print("Metadata updated successfully!")

# Verify metadata
results = collection.get(
    include=["documents", "metadatas"]
)

for doc_id, document, metadata in zip(
    results["ids"],
    results["documents"],
    results["metadatas"]
):
    print(f"\nID: {doc_id}")
    print(f"Document: {document}")
    print(f"Metadata: {metadata}")
