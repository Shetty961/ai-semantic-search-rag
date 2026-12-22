
import chromadb
from pathlib import Path

# Database storage location
DB_PATH = Path(__file__).parent / "chroma_db"

# Create a persistent ChromaDB client
client = chromadb.PersistentClient(path=str(DB_PATH))

print("ChromaDB connected successfully!")

# Create or access a collection
collection = client.get_or_create_collection(
    name="ai_documents",
    metadata={"hnsw:space": "cosine"}
)

print("Collection created successfully!")

# Display collection information
print("Collection name:", collection.name)
print("Collection count:", collection.count())

# List all available collections
print("\nAvailable collections:")

for col in client.list_collections():
    print("-", col.name)
