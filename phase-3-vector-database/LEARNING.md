# Phase 3 – Vector Database using ChromaDB

## 1. What is a Vector Database?

A vector database stores numerical vectors called **embeddings** and helps retrieve documents based on their meaning.

In traditional search, we search using exact keywords.

Example:

Query: "How can I make API responses faster?"

A keyword search might look for the exact words "API" and "faster".

Semantic search understands the meaning and can retrieve a document about Redis caching, even if the wording is different.

### Why do we need a vector database?

In Phase 2, I built semantic search using NumPy.

However, as the number of documents increases, we need better ways to:
- Store embeddings.
- Retrieve similar documents.
- Filter documents using metadata.
- Add, update and delete records.
- Persist data between application restarts.

ChromaDB helps us manage these operations.

---

## 2. What is ChromaDB?

ChromaDB is an open-source vector database used to store and search embeddings.

Important concepts:

| Concept | Meaning |
|---|---|
| Client | Connects to the database |
| Collection | A group of stored records |
| Document | Original text |
| Embedding | Numerical representation of text |
| ID | Unique identifier for a record |
| Metadata | Additional information about a document |
| Query | Searches for similar vectors |

### Connecting to ChromaDB

```python
import chromadb
from pathlib import Path

DB_PATH = Path(__file__).parent / "chroma_db"

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_or_create_collection(
    name="ai_documents",
    metadata={"hnsw:space": "cosine"}
)
```

`PersistentClient` stores the database locally so that records remain available after restarting the application.

---

## 3. Adding Documents and Embeddings

ChromaDB can store documents along with their embeddings and metadata.

I used Ollama with the `nomic-embed-text` model to generate embeddings.

### Generate document embedding

```python
import ollama

def generate_embedding(text):
    response = ollama.embed(
        model="nomic-embed-text",
        input="search_document: " + text
    )

    return response["embeddings"][0]
```

The embedding model generates a 768-dimensional vector.

### Store documents

```python
collection.add(
    ids=["doc_1"],
    documents=["Redis is used for caching API responses."],
    embeddings=[embedding],
    metadatas=[{"category": "database"}]
)
```

Each record contains:
- ID: Unique document identifier.
- Document: Original text.
- Embedding: Numerical vector.
- Metadata: Additional category information.

**Important:** Document embeddings use the `search_document:` prefix.

---

## 4. Semantic Search using ChromaDB

To search, we convert the user's query into an embedding and send it to ChromaDB.

### Generate query embedding

```python
def generate_query_embedding(query):
    response = ollama.embed(
        model="nomic-embed-text",
        input="search_query: " + query
    )

    return response["embeddings"][0]
```

**Important:** Query embeddings use the `search_query:` prefix.

### Search for similar documents

```python
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    include=[
        "documents",
        "distances",
        "metadatas"
    ]
)
```

ChromaDB returns the most similar documents.

### Understanding cosine distance

Because the collection uses cosine distance:

```python
similarity = 1 - distance
```

Example:

```text
Distance:   0.3640
Similarity: 0.6360
```

A smaller cosine distance means the document is more similar to the query.

Note: Similarity is a numerical comparison score, not a probability or guaranteed relevance percentage.

---

## 5. Metadata Filtering

Metadata stores additional information about documents.

Example:

```python
{
    "category": "database"
}
```

We can use metadata to search only within a particular category.

### Example

```python
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    where={"category": "database"},
    include=[
        "documents",
        "distances",
        "metadatas"
    ]
)
```

This searches only documents whose category is `database`.

### Categories used in this project

| Document | Category |
|---|---|
| FastAPI | framework |
| Redis | database |
| Docker | devops |
| Python ML | machine_learning |
| GitHub Actions | devops |
| Vector embeddings | ai |
| Flask | framework |
| ChromaDB | database |

**Key learning:** Semantic search finds documents by meaning, while metadata filtering restricts the search to matching records.

---

## 6. Add, Update, Upsert and Delete

ChromaDB supports document management operations.

### Add

Adds a new document.

```python
collection.add(
    ids=["doc_8"],
    documents=["MongoDB is a NoSQL database."],
    embeddings=[embedding],
    metadatas=[{"category": "database"}]
)
```

### Update

Updates an existing record.

```python
collection.update(
    ids=["doc_8"],
    documents=["MongoDB is a document-oriented NoSQL database."],
    embeddings=[new_embedding],
    metadatas=[{"category": "database"}]
)
```

When the document text changes, its embedding should also be regenerated.

### Upsert

Inserts a record if its ID does not exist, or updates it if it already exists.

```python
collection.upsert(
    ids=["doc_8"],
    documents=["MongoDB stores data as documents."],
    embeddings=[embedding],
    metadatas=[{"category": "database"}]
)
```

### Delete

Deletes a record using its ID.

```python
collection.delete(
    ids=["doc_8"]
)
```

### Difference

| Operation | Purpose |
|---|---|
| add() | Insert a new record |
| update() | Update an existing record |
| upsert() | Insert or update |
| delete() | Remove a record |

---

## 7. Database Persistence

Persistence means data remains stored even after the Python application stops.

We used:

```python
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
```

ChromaDB automatically saves data in the specified directory.

Project storage:

```text
phase-3-vector-database/
└── chroma_db/
    └── chroma.sqlite3
```

To verify persistence, we restarted Python and connected to the same database.

```python
collection = client.get_collection(
    name="ai_documents"
)

print(collection.count())
```

Result:

```text
Document count: 8
```

All eight documents and their metadata were successfully retrieved.

**Key learning:** Persistent storage allows an application to reuse previously stored embeddings without generating them again every time.

---

## 8. Complete ChromaDB Semantic Search Engine

I combined the previous concepts into:

```text
chroma_search_engine.py
```

The application supports:

1. Connecting to ChromaDB.
2. Generating document embeddings.
3. Generating query embeddings.
4. Adding or updating documents.
5. Performing semantic search.
6. Filtering by category.
7. Returning Top-K results.
8. Displaying similarity scores and metadata.

### Experiment 1: Search without metadata filtering

Query:

```text
How can I cache frequently requested API responses?
```

Top result:

```text
Redis is an in-memory database used for caching API responses.
```

Similarity:

```text
0.6360
```

### Experiment 2: Search within framework category

Query:

```text
Which framework can build APIs?
```

Category:

```text
framework
```

Results:

1. FastAPI – 0.7132