
import chromadb
import ollama

from pathlib import Path


# ----------------------------------
# 1. DATABASE CONNECTION
# ----------------------------------

DB_PATH = Path(__file__).parent / "chroma_db"

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_or_create_collection(
    name="ai_documents",
    metadata={"hnsw:space": "cosine"}
)


# ----------------------------------
# 2. DOCUMENT EMBEDDING
# ----------------------------------

def generate_document_embedding(text):

    response = ollama.embed(
        model="nomic-embed-text",
        input="search_document: " + text
    )

    return response["embeddings"][0]


# ----------------------------------
# 3. QUERY EMBEDDING
# ----------------------------------

def generate_query_embedding(query):

    response = ollama.embed(
        model="nomic-embed-text",
        input="search_query: " + query
    )

    return response["embeddings"][0]


# ----------------------------------
# 4. ADD NEW DOCUMENT
# ----------------------------------

def add_document(doc_id, document, category):

    embedding = generate_document_embedding(document)

    collection.upsert(
        ids=[doc_id],
        documents=[document],
        embeddings=[embedding],
        metadatas=[{"category": category}]
    )

    print("Document added or updated successfully!")


# ----------------------------------
# 5. SEMANTIC SEARCH
# ----------------------------------

def semantic_search(query, top_k=3, category=None):

    query_embedding = generate_query_embedding(query)

    query_args = {
        "query_embeddings": [query_embedding],
        "n_results": top_k,
        "include": [
            "documents",
            "distances",
            "metadatas"
        ]
    }

    # Apply metadata filtering when requested
    if category:
        query_args["where"] = {
            "category": category
        }

    results = collection.query(**query_args)

    return results


# ----------------------------------
# 6. DISPLAY RESULTS
# ----------------------------------

def display_results(results):

    documents = results["documents"][0]
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]

    if not documents:
        print("\nNo matching documents found.")
        return

    print("\nSearch Results:\n")

    for rank, (document, distance, metadata) in enumerate(
        zip(documents, distances, metadatas),
        start=1
    ):

        similarity = 1 - distance

        print(f"Rank: {rank}")
        print(f"Document: {document}")
        print(f"Similarity: {similarity:.4f}")
        print(f"Metadata: {metadata}")
        print("-" * 60)


# ----------------------------------
# 7. MAIN APPLICATION
# ----------------------------------

def main():

    print("=" * 50)
    print("CHROMADB SEMANTIC SEARCH ENGINE")
    print("=" * 50)

    print("\nCollection:", collection.name)
    print("Documents stored:", collection.count())

    print("\nAvailable categories:")
    print("database")
    print("framework")
    print("devops")
    print("machine_learning")
    print("ai")
    print("all")

    query = input("\nEnter your search query: ")

    category = input(
        "Enter category (or all): "
    ).strip().lower()

    if category == "all":
        category = None

    top_k = int(
        input("Number of results (Top-K): ")
    )

    results = semantic_search(
        query=query,
        top_k=top_k,
        category=category
    )

    display_results(results)


if __name__ == "__main__":
    main()
