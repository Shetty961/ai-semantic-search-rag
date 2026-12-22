
import ollama
import numpy as np
from pathlib import Path

# Index location
INDEX_PATH = Path(__file__).parent / "document_index.npz"

documents = [
    "FastAPI is a Python framework for building APIs.",
    "Redis is an in-memory data store used to cache API responses. It stores frequently requested data in memory so applications can retrieve information faster and reduce database queries.",
    "Docker packages applications into containers.",
    "Python is widely used for machine learning.",
    "GitHub Actions automates software deployment.",
    "Vector embeddings represent text as numerical vectors.",
    "Flask is a lightweight Python web framework.",
    "ChromaDB is a vector database used to store embeddings.",
    "PostgreSQL is a relational database used to store structured data."
]


def generate_embeddings(texts):
    inputs = ["search_document: " + text for text in texts]

    response = ollama.embed(
        model="nomic-embed-text",
        input=inputs
    )

    return np.array(response["embeddings"])


def normalize_embeddings(embeddings):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def save_index(documents, embeddings):
    np.savez(
        INDEX_PATH,
        documents=np.array(documents),
        embeddings=embeddings
    )
    print("Document index saved!")


def load_index():
    data = np.load(INDEX_PATH, allow_pickle=False)

    documents = data["documents"].tolist()
    embeddings = data["embeddings"]

    return documents, embeddings


def update_index(current_documents):

    # Remove duplicate documents from the current collection
    current_documents = list(dict.fromkeys(current_documents))

    if INDEX_PATH.exists():

        print("Loading existing document index...")

        existing_documents, existing_embeddings = load_index()

        # Identify documents that are not already indexed
        existing_set = set(existing_documents)

        new_documents = [
            doc for doc in current_documents
            if doc not in existing_set
        ]

        if new_documents:

            print(f"Found {len(new_documents)} new document(s).")

            # Generate embeddings only for new documents
            new_embeddings = generate_embeddings(new_documents)

            # Normalize new embeddings
            new_embeddings = normalize_embeddings(new_embeddings)

            # Combine old and new embeddings
            updated_embeddings = np.vstack([
                existing_embeddings,
                new_embeddings
            ])

            updated_documents = existing_documents + new_documents

            # Save updated index
            save_index(updated_documents, updated_embeddings)

            print("Index updated successfully!")

            return updated_documents, updated_embeddings

        else:

            print("No new documents found.")
            print("Using existing index.")

            return existing_documents, existing_embeddings

    else:

        print("No existing index found.")
        print("Generating embeddings for all documents...")

        embeddings = generate_embeddings(current_documents)
        embeddings = normalize_embeddings(embeddings)

        save_index(current_documents, embeddings)

        return current_documents, embeddings



def semantic_search(query, documents, embeddings, top_k=3):
    query_input = "search_query: " + query

    response = ollama.embed(
        model="nomic-embed-text",
        input=query_input
    )

    query_embedding = np.array(response["embeddings"][0])
    query_embedding = query_embedding / max(
        np.linalg.norm(query_embedding), 1e-12
    )

    similarities = embeddings @ query_embedding

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "document": documents[index],
            "score": float(similarities[index])
        })

    return results




# Main program

documents, document_embeddings = update_index(documents)

print("\nIndex ready!")
print("Total documents:", len(documents))
print("Embedding shape:", document_embeddings.shape)

query = input("\nEnter your search query: ")

results = semantic_search(
    query,
    documents,
    document_embeddings,
    top_k=3
)

print("\nTop search results:\n")

for rank, result in enumerate(results, start=1):
    print(f"Rank: {rank}")
    print(f"Document: {result['document']}")
    print(f"Similarity: {result['score']:.4f}")
    print("-" * 60)
