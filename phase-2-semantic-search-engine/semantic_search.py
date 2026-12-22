
import ollama
import numpy as np


# --------------------------------
# STEP 1: DOCUMENT COLLECTION
# --------------------------------

documents = [
    "FastAPI is a Python framework for building APIs.",
    "Redis is an in-memory data store used to cache API responses. "
    "It stores frequently requested data in memory so applications "
    "can retrieve information faster and reduce database queries.",
    "Docker packages applications into containers.",
    "Python is widely used for machine learning.",
    "GitHub Actions automates software deployment.",
    "Vector embeddings represent text as numerical vectors.",
    "Flask is a lightweight Python web framework.",
    "ChromaDB is a vector database used to store embeddings."
]


# --------------------------------
# STEP 2: GENERATE EMBEDDINGS
# --------------------------------

def generate_embeddings(texts):

    # Nomic retrieval instruction for documents
    inputs = [
        "search_document: " + text
        for text in texts
    ]

    response = ollama.embed(
        model="nomic-embed-text",
        input=inputs
    )

    embeddings = np.array(response["embeddings"])

    return embeddings


# --------------------------------
# STEP 3: NORMALIZE VECTORS
# --------------------------------

def normalize_embeddings(embeddings):

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    return embeddings / norms


# --------------------------------
# STEP 4: SEMANTIC SEARCH
# --------------------------------

def semantic_search(query, documents, embeddings, top_k=3):

    # Generate query embedding
    query_input = "search_query: " + query

    response = ollama.embed(
        model="nomic-embed-text",
        input=query_input
    )

    query_embedding = np.array(
        response["embeddings"][0]
    )

    # Normalize query vector
    query_embedding = query_embedding / np.linalg.norm(
        query_embedding
    )

    # Calculate cosine similarities
    similarities = embeddings @ query_embedding

    # Get indices of highest scores
    top_indices = np.argsort(similarities)[::-1][:top_k]

    # Return results
    results = []

    for index in top_indices:

        results.append({
            "document": documents[index],
            "score": float(similarities[index])
        })

    return results


# --------------------------------
# STEP 5: EXECUTION
# --------------------------------

print("Generating document embeddings...")

document_embeddings = generate_embeddings(documents)

document_embeddings = normalize_embeddings(
    document_embeddings
)

print("Document embeddings generated!")
print("Embedding shape:", document_embeddings.shape)


# User query
query = "How can I cache frequently requested API responses to reduce response time?"

results = semantic_search(
    query,
    documents,
    document_embeddings,
    top_k=3
)


print("\nSearch Query:", query)
print("\nTop 3 Search Results:\n")

for rank, result in enumerate(results, start=1):

    print(f"Rank: {rank}")
    print(f"Document: {result['document']}")
    print(f"Similarity: {result['score']:.4f}")
    print("-" * 60)
