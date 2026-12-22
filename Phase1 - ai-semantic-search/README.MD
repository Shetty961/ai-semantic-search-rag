# Phase 1: AI Semantic Search – Vector Embeddings and Cosine Similarity

## Overview

This phase focuses on understanding how machines represent the meaning of text using numerical vectors and how semantic similarity can be measured using cosine similarity.

We use Ollama with the Nomic Embed Text model to generate text embeddings locally and NumPy to perform vector operations.

## Learning Objectives

- Understand vector embeddings.
- Learn how embedding models convert text into numerical vectors.
- Understand embedding dimensions.
- Generate embeddings using Ollama.
- Understand cosine similarity.
- Calculate similarity between different sentences.
- Explore semantic relationships between text inputs.

## Technologies Used

- Python
- Ollama
- Nomic Embed Text
- NumPy

## 1. Vector Embeddings

Vector embeddings are numerical representations of text that capture semantic meaning.

An embedding model converts a sentence into a fixed-length list of numbers called a vector.

Example:

Input:

```text
Python is a programming language.
```

Output:

```python
[0.0123, -0.0456, 0.0789, ...]
```

The Nomic Embed Text model generates a 768-dimensional vector.

Similar sentences generally produce vectors that are close in the embedding space.

## 2. Cosine Similarity

Cosine similarity measures the directional similarity between two vectors.

It helps determine how semantically similar two text inputs are.

Formula:

```text
Cosine Similarity =
(A . B) / (||A|| * ||B||)
```

Where:

- A and B are embedding vectors.
- A . B represents the dot product.
- ||A|| and ||B|| represent vector magnitudes.

A higher score generally indicates greater similarity.

## 3. Implementation

The implementation is available in:

`embeddings.py`

The program:

1. Accepts multiple text inputs.
2. Generates embeddings using Ollama.
3. Extracts 768-dimensional vectors.
4. Stores embeddings using NumPy.
5. Calculates cosine similarity between sentence pairs.
6. Displays similarity scores.

## 4. Setup and Execution

### Install dependencies

```bash
pip install ollama numpy
```

### Download the embedding model

```bash
ollama pull nomic-embed-text
```

### Run the implementation

```bash
python embeddings.py
```

## 5. Key Learnings

- Embeddings convert text into numerical vectors.
- Each embedding contains multiple numerical dimensions.
- Similar meanings generally produce similar vector representations.
- Cosine similarity helps compare embedding vectors.
- NumPy makes vector calculations efficient.
- Embeddings are the foundation of semantic search and RAG applications.

## 6. Next Phase

**Phase 2: Semantic Search Engine**

In the next phase, we will build a semantic search engine that accepts user queries and automatically retrieves the Top-K most relevant documents based on embedding similarity.

---

**Phase:** 01

**Project:** AI Semantic Search and RAG Chatbot

**Status:** In Progress