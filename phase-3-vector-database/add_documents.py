
import ollama
import chromadb
from pathlib import Path

# Database location
DB_PATH = Path(__file__).parent / "chroma_db"

# Connect to ChromaDB
client = chromadb.PersistentClient(path=str(DB_PATH))

# Get existing collection
collection = client.get_or_create_collection(
    name="ai_documents",
    metadata={"hnsw:space": "cosine"}
)

# Our documents
documents = [
    "FastAPI is a Python framework for building APIs.",
    "Redis is an in-memory database used for caching API responses.",
    "Docker packages applications into containers.",
    "Python is widely used for machine learning.",
    "GitHub Actions automates software deployment.",
    "Vector embeddings represent text as numerical vectors.",
    "Flask is a lightweight Python web framework.",
    "ChromaDB is a vector database used to store embeddings."
]

# Generate embeddings using Ollama
def generate_embeddings(texts):

    inputs = [
        "search_document: " + text
        for text in texts
    ]

    response = ollama.embed(
        model="nomic-embed-text",
        input=inputs
    )

    return response["embeddings"]


# Generate document embeddings
print("Generating embeddings...")

embeddings = generate_embeddings(documents)

print("Embeddings generated!")
print("Number of embeddings:", len(embeddings))
print("Embedding dimensions:", len(embeddings[0]))

# Create unique IDs
ids = [
    f"doc_{i}"
    for i in range(len(documents))
]

# Metadata for each document
metadatas = [
    {"category": "technology"}
    for _ in documents
]

# Add data to ChromaDB
collection.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)

print("\nDocuments added successfully!")

# Verify stored records
print("Collection count:", collection.count())

# Retrieve stored records
stored_data = collection.get(
    include=["documents", "metadatas"]
)

print("\nStored documents:")

for doc_id, document, metadata in zip(
    stored_data["ids"],
    stored_data["documents"],
    stored_data["metadatas"]
):
    print(f"\nID: {doc_id}")
    print(f"Document: {document}")
    print(f"Metadata: {metadata}")
