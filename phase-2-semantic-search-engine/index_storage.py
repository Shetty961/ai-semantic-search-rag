
import numpy as np

# Sample document embeddings
embeddings = np.array([
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6],
    [0.7, 0.8, 0.9]
])

# Sample documents
documents = np.array([
    "Python is a programming language",
    "Redis is used for caching",
    "Docker is used for containers"
])

# Save documents and embeddings
np.savez(
    "document_index.npz",
    embeddings=embeddings,
    documents=documents
)

print("Index saved successfully!")

# Load saved index
saved_data = np.load("document_index.npz")

loaded_embeddings = saved_data["embeddings"]
loaded_documents = saved_data["documents"]

print("\nLoaded documents:")
print(loaded_documents)

print("\nEmbedding shape:")
print(loaded_embeddings.shape)
