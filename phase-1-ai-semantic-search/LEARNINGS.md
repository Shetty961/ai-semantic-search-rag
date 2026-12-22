# Phase 1 – Vector Embeddings and Cosine Similarity

## 1. Overview

In this phase, we learned how machines represent text using numerical vectors and how to measure the similarity between different text inputs.

We used Ollama with the Nomic Embed Text model to generate embeddings locally and NumPy to perform mathematical operations on vectors.

### Learning Objectives

- Understand vector embeddings.
- Understand how embedding models work.
- Learn vector dimensions.
- Generate text embeddings using Ollama.
- Understand cosine similarity.
- Calculate similarity between text inputs.
- Compare semantically similar and dissimilar sentences.

---

## 2. What Are Vector Embeddings?

Vector embeddings are numerical representations of text that capture its semantic meaning.

Computers work with numbers rather than understanding natural language like humans.

An embedding model converts text into a list of numbers called a vector.

Example:

**Input:**

```text
Python is a programming language.
```

**Output (illustrative):**

```python
[0.0123, -0.0456, 0.0789, 0.0234, ...]
```

These numbers collectively represent information about the meaning of the input text.

### Important Concept

Texts with similar meanings generally have vectors that are close to each other in the embedding space.

Example:

- I love playing cricket.
- Cricket is my favourite sport.

These sentences have similar meanings, so their embeddings are expected to be similar.

---

## 3. What Is a Vector?

A vector is a list of numerical values.

Example:

```python
vector = [0.25, 0.45, 0.89, 0.12]
```

This vector contains four dimensions.

An embedding model can generate vectors containing hundreds or thousands of dimensions.

### What Are Dimensions?

Dimensions represent the number of numerical values in an embedding vector.

For example:

```python
embedding = [0.12, 0.45, 0.78, ...]
```

Our embedding model generates 768-dimensional vectors.

This means each text input is represented using 768 numerical values.

---

## 4. Embedding Models

An embedding model converts text into numerical vectors.

Different embedding models have different architectures, dimensions, capabilities and performance characteristics.

### Models Covered

| Model | Dimensions | Usage |
|---|---:|---|
| text-embedding-3-small | 1536 | General-purpose embeddings |
| text-embedding-3-large | 3072 | Higher-quality embeddings |
| BGE-M3 | 1024 | Multilingual embeddings |
| Cohere Embed v4 | 1024 | Search applications |
| Nomic Embed Text | 768 | Local embedding generation |

### Model Used in Our Project

**Nomic Embed Text**

Why we selected it:

- Runs locally using Ollama.
- No per-token API cost.
- Generates 768-dimensional embeddings.
- Useful for local semantic search experiments.

---

## 5. Generating Embeddings Using Ollama

### Installation

```bash
pip install ollama numpy
```

Download the embedding model:

```bash
ollama pull nomic-embed-text
```

### Python Implementation

```python
import ollama

text = "Python is a programming language"

response = ollama.embed(
    model="nomic-embed-text",
    input=text
)

embedding = response["embeddings"][0]

print("Text:", text)
print("Dimensions:", len(embedding))
print("First 5 values:", embedding[:5])
```

### Understanding the Code

1. We provide text as input.
2. Ollama passes the text to the embedding model.
3. The model converts the text into numerical values.
4. We extract the generated embedding.
5. We check the number of dimensions.

**Result:** One text input is converted into a vector containing 768 numerical values.

---

## 6. Generating Multiple Embeddings

Instead of generating embeddings for individual sentences, we can provide multiple texts in one request.

### Example

```python
texts = [
    "I love playing cricket",
    "Cricket is my favourite sport",
    "I enjoy learning Python programming"
]

response = ollama.embed(
    model="nomic-embed-text",
    input=texts
)

embeddings = response["embeddings"]

print("Number of embeddings:", len(embeddings))
print("Dimensions:", len(embeddings[0]))
```

### Expected Output

```text
Number of embeddings: 3
Dimensions: 768
```

### Understanding the Result

- 3 input sentences.
- 3 generated embedding vectors.
- Each vector contains 768 numerical values.

Therefore, the embedding matrix shape is:

```text
(3, 768)
```

---

## 7. What Is Cosine Similarity?

Cosine similarity measures how similar two vectors are by comparing their directions.

In AI applications, we use it to compare the semantic similarity of text embeddings.

### Why Do We Need It?

Suppose we have two sentences:

Sentence 1: I love playing cricket.

Sentence 2: Cricket is my favourite sport.

We want to know whether their meanings are similar.

We convert both sentences into embeddings and calculate cosine similarity.

### Cosine Similarity Formula

```text
Similarity = (A · B) / (||A|| × ||B||)
```

Where:

- A and B are embedding vectors.
- A · B represents the dot product.
- ||A|| represents the magnitude of vector A.
- ||B|| represents the magnitude of vector B.

### Understanding the Scores

| Score | General interpretation |
|---:|---|
| 1.0 | Same direction |
| 0.8 | Highly similar |
| 0.5 | Some similarity |
| 0.0 | Orthogonal directions |
| -1.0 | Opposite directions |

These are illustrative interpretations, not fixed relevance thresholds. Actual scores depend on the embedding model and dataset.

---

## 8. Implementing Cosine Similarity Using NumPy

### Python Implementation

```python
import numpy as np

def cosine_similarity(a, b):

    similarity = np.dot(a, b) / (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    return similarity
```

### Understanding the Functions

**1. np.dot(a, b)**

Calculates the dot product between two vectors.

**2. np.linalg.norm(a)**

Calculates the magnitude or length of vector A.

**3. np.linalg.norm(b)**

Calculates the magnitude or length of vector B.

Finally, we divide the dot product by the product of the two magnitudes.

---

## 9. Practical Experiment – Comparing Multiple Texts

We compared four sentences:

```python
texts = [
    "I love playing cricket",
    "Cricket is my favourite sport",
    "I enjoy learning Python programming",
    "Python is a programming language"
]
```

We generated embeddings for all four sentences and calculated cosine similarity between every unique pair.

### Important Observations

- Cricket-related sentences are semantically related.
- Python-related sentences are semantically related.
- Cricket and programming sentences are generally less related.

### Learning Outcome

Cosine similarity allows us to measure semantic relationships mathematically instead of relying only on exact keyword matching.

---

## 10. Vector Normalization

Normalization converts a vector into a unit vector with a magnitude of 1.

### Formula

```text
Normalized Vector = Vector / Vector Magnitude
```

### NumPy Implementation

```python
norm = np.linalg.norm(embedding)

normalized_embedding = embedding / norm
```

### Why Do We Normalize?

When two vectors are normalized, cosine similarity can be calculated using only their dot product.

```python
similarity = np.dot(a, b)
```

This makes similarity calculations simpler and efficient.

---

## 11. Important Concepts Learned

| Concept | What I Learned |
|---|---|
| Embedding | Numerical representation of text meaning |
| Vector | List of numerical values |
| Dimensions | Number of values in a vector |
| Embedding model | Converts text into vectors |
| Cosine similarity | Measures directional similarity |
| Dot product | Mathematical operation between vectors |
| Magnitude | Length of a vector |
| Normalization | Converts a vector into unit length |
| Semantic similarity | Similarity based on meaning |

---

## 12. Technologies Used

- Python
- Ollama
- Nomic Embed Text
- NumPy

---

## 13. Practical Implementation

Refer to:

`embeddings.py`

This file contains the implementation for:

1. Generating embeddings using Ollama.
2. Generating embeddings for multiple sentences.
3. Converting embeddings into NumPy arrays.
4. Implementing cosine similarity.
5. Comparing multiple text inputs.

---

## 14. Phase 1 Completion Summary

By completing this phase, I learned how to convert text into numerical vectors and compare the semantic similarity of different text inputs.

I implemented embedding generation using Ollama and cosine similarity using NumPy.

These concepts form the mathematical and practical foundation for semantic search, vector databases and Retrieval-Augmented Generation.

### Next Phase

**Phase 2 – Semantic Search Engine**

Learn how to use embeddings and cosine similarity to automatically retrieve the most relevant documents for a user's query.

---

**Project:** AI Semantic Search and RAG Chatbot

**Phase:** 01 – Vector Embeddings and Cosine Similarity

**Status:** Completed