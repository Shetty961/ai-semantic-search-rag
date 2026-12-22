# Phase 2 – Semantic Search Engine

## 1. What is Semantic Search?

Semantic Search is a search technique that finds information based on meaning rather than only matching exact keywords.

For example:

User Query:
"How can I make my API responses faster?"

Relevant Document:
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

- Model: nomic-embed-text
- Dimensions: 768
- Library: Ollama Python

For 8 documents, the embedding matrix shape is:

(8, 768)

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

If top_k = 3, the search engine returns the three highest-ranking documents.

Implementation:

```python
top_indices = np.argsort(similarities)[::-1][:top_k]
```

## 7. Experiments and Observations

### Experiment 1

Query:

"How can I make my API responses faster?"

Initial observation:

FastAPI ranked first because the query mentioned APIs. Redis was not included in the Top 3.

### Experiment 2

Improved Redis document with more context about caching API responses.

Updated query:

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

## 9. Next Concepts to Learn

- Document indexing.
- Persistent embedding storage.
- Separating indexing from searching.
- Vector databases.
- Efficient retrieval.

## 10. Practical Implementation

Refer to:

`semantic_search.py`

This file contains the implementation of our semantic search engine using Python, Ollama and NumPy.
