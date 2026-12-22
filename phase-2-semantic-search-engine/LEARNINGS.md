# Phase 2 – Semantic Search Engine

## 1. What is Semantic Search?

Semantic Search is a search technique that finds information based on meaning rather than only matching exact keywords.

For example:

**User Query:**

"How can I make my API responses faster?"

**Relevant Document:**

"Redis is an in-memory database used for caching API responses."

Even though the exact words are different, semantic search can identify their relationship using vector embeddings.

## 2. How Semantic Search Works

1. Collect documents.
2. Convert documents into embeddings.
3. Convert the user query into an embedding.
4. Calculate cosine similarity between the query and document embeddings.
5. Rank documents based on similarity scores.
6. Return the Top-K relevant documents.

## 3. Document Embeddings

Document embeddings are numerical representations of documents.

We use Ollama with the Nomic Embed Text model.

- Model: `nomic-embed-text`
- Dimensions: 768
- Library: Ollama Python

For 8 documents, the embedding matrix shape is:

```text
(8, 768)
```

This means we have 8 document vectors, each containing 768 numerical values.

## 4. Vector Normalization

Normalization converts vectors into unit vectors with a magnitude of 1.

Formula:

Normalized Vector = Vector / Vector Magnitude

Why normalize?

After normalization, cosine similarity can be calculated using a simple dot product.

## 5. Cosine Similarity

Cosine similarity measures the directional similarity between two vectors.

When vectors are normalized:

Cosine Similarity = Dot Product of Two Vectors

A higher score generally indicates greater semantic similarity.

## 6. Top-K Retrieval

Top-K retrieval returns the K documents with the highest similarity scores.

Example:

If `top_k = 3`, the search engine returns the three highest-ranking documents.

Implementation:

```python
top_indices = np.argsort(similarities)[::-1][:top_k]
```

## 7. Experiments and Observations

### Experiment 1

**Query:**

"How can I make my API responses faster?"

Initial observation:

FastAPI ranked first because the query mentioned APIs. Redis was not included in the Top 3.

### Experiment 2

We improved the Redis document with more context about caching API responses.

**Updated Query:**

"How can I cache frequently requested API responses to reduce response time?"

Results:

| Rank | Document | Similarity |
|---|---|---:|
| 1 | Redis | 0.6382 |
| 2 | FastAPI | 0.5514 |
| 3 | Python ML | 0.5090 |

Observation:

Improving document context and query specificity helped Redis rank first.

However, similarity scores do not guarantee that every returned document is relevant.

## 8. Important Learnings

- Semantic search understands meaning rather than only keywords.
- Documents and queries must be converted into embeddings.
- Cosine similarity measures vector similarity.
- Normalization allows efficient dot-product comparison.
- Top-K retrieval ranks documents based on similarity.
- Document quality and query formulation influence retrieval results.

## 9. Persistent Document Indexing

### What is Persistent Indexing?

Persistent indexing means generating document embeddings once, saving them to disk, and reusing them whenever the application runs.

Without persistent indexing, the application generates embeddings for all documents every time it starts.

This wastes time and computational resources.

With persistent indexing, we generate embeddings once and save them in a file.

### Why Do We Need It?

Imagine we have 10,000 documents.

**Without persistent indexing:**

- First run: Generate 10,000 embeddings.
- Second run: Generate 10,000 embeddings again.
- Third run: Generate 10,000 embeddings again.

**With persistent indexing:**

- First run: Generate and save 10,000 embeddings.
- Second run: Load the saved embeddings.
- Third run: Load the saved embeddings.

This avoids unnecessary embedding generation.

### Saving Embeddings Using NumPy

NumPy provides the `np.savez()` function to save multiple arrays in a single file.

Example:

```python
np.savez(
    "document_index.npz",
    embeddings=embeddings,
    documents=np.array(documents)
)
```

Here:

- `embeddings` stores document vectors.
- `documents` stores the original text.
- `document_index.npz` is the saved index file.

### Loading Saved Embeddings

We use `np.load()` to load the saved index.

```python
data = np.load("document_index.npz")

loaded_embeddings = data["embeddings"]
loaded_documents = data["documents"]
```

Now we can reuse the stored embeddings without generating them again.

### Persistent Indexing Workflow

1. Check whether the index file exists.
2. If it exists, load the saved documents and embeddings.
3. If it does not exist, generate document embeddings.
4. Normalize the embeddings.
5. Save the documents and embeddings.
6. Perform semantic search using the loaded index.

### Implementation in Our Project

File: `semantic_search.py`

We used:

- `Path(__file__).parent` to locate the index file relative to the Python script.
- `Path.exists()` to check whether the index exists.
- `np.savez()` to save documents and embeddings.
- `np.load()` to load the saved index.

### Practical Experiment

We executed the semantic search program twice.

**First run:**

- Generated document embeddings.
- Saved the embeddings in `document_index.npz`.
- Performed semantic search.

**Second run:**

- Loaded the existing document index.
- Skipped document embedding generation.
- Performed semantic search using saved embeddings.

Both runs returned matching search results.

### Important Learning

Persistent indexing improves efficiency by avoiding repeated embedding generation for unchanged documents.

## 10. Incremental Indexing

### What is Incremental Indexing?

Incremental indexing means adding new documents to an existing index without regenerating embeddings for all previously indexed documents.

For example:

- Existing index contains 8 documents.
- We add 1 new PostgreSQL document.
- The system generates only 1 new embedding.
- The existing 8 embeddings are reused.
- The updated index contains 9 documents and 9 embeddings.

### Why Do We Need It?

Without incremental indexing, adding a new document could require regenerating embeddings for the entire document collection.

Incremental indexing saves computation and time by processing only new documents.

### How We Implemented It

**1. Remove duplicate documents**

```python
current_documents = list(dict.fromkeys(current_documents))
```

**2. Identify existing documents**

```python
existing_set = set(existing_documents)
```

**3. Find new documents**

```python
new_documents = [
    doc for doc in current_documents
    if doc not in existing_set
]
```

**4. Generate embeddings only for new documents**

```python
new_embeddings = generate_embeddings(new_documents)
new_embeddings = normalize_embeddings(new_embeddings)
```

**5. Combine existing and new embeddings**

```python
updated_embeddings = np.vstack([
    existing_embeddings,
    new_embeddings
])
```

**6. Save the updated index**

```python
save_index(updated_documents, updated_embeddings)
```

### Practical Experiment

We tested incremental indexing by adding a PostgreSQL document.

**Initial index:**

- Documents: 8
- Embeddings: 8
- Embedding shape: `(8, 768)`

**After adding PostgreSQL:**

- New documents detected: 1
- New embeddings generated: 1
- Total documents: 9
- Total embeddings: 9
- Embedding shape: `(9, 768)`

When we ran the program again, it detected no new documents and reused the existing index.

### Important Limitations

Our current implementation detects new documents and avoids exact duplicate documents.

It does not automatically detect modified documents or remove deleted documents from the index.

### Key Learning

Incremental indexing improves the efficiency of a semantic search engine by updating the index with only new documents instead of regenerating all document embeddings.

## 11. Final Project Implementation

File:

`semantic_search.py`

The implementation includes:

1. Document collection.
2. Document embedding generation.
3. Vector normalization.
4. Persistent index storage.
5. Loading saved embeddings.
6. Incremental indexing.
7. Query embedding generation.
8. Cosine similarity calculation.
9. Similarity ranking.
10. Top-K document retrieval.

### Technologies Used

- Python
- Ollama
- Nomic Embed Text
- NumPy
- pathlib

## 12. Phase 2 Completion Summary

In this phase, we built a basic semantic search engine using Python, Ollama, Nomic Embed Text and NumPy.

The engine can:

1. Generate document embeddings.
2. Generate query embeddings.
3. Normalize embeddings.
4. Calculate cosine similarity.
5. Rank documents by similarity.
6. Retrieve Top-K relevant documents.
7. Save embeddings using NumPy.
8. Load previously saved embeddings.
9. Detect and add new documents incrementally.
10. Avoid generating embeddings again for unchanged documents.

### Phase 2 Progress

| Topic | Status |
|---|---|
| Vector embeddings | Completed |
| Cosine similarity | Completed |
| Document embedding generation | Completed |
| Query embedding generation | Completed |
| Similarity ranking | Completed |
| Top-K retrieval | Completed |
| Persistent indexing | Completed |
| Incremental indexing | Completed |
| Practical testing | Completed |
| Documentation | Completed |

### Next Phase

**Phase 3: Vector Databases using ChromaDB**

We will learn how vector databases store, manage and retrieve embeddings efficiently.