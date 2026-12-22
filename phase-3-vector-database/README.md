# Phase 3 – Vector Database using ChromaDB

## Overview

This phase focuses on building a semantic search engine using **ChromaDB**, a vector database.

In Phase 2, semantic search was implemented using NumPy by manually calculating cosine similarity and ranking documents.

In Phase 3, ChromaDB is used to store embeddings, retrieve similar documents, filter results using metadata, and manage document records.

The project uses **Ollama with the Nomic Embed Text model** to generate embeddings locally.

## Objectives

- Understand vector databases and ChromaDB.
- Generate document and query embeddings using Ollama.
- Store embeddings and documents in ChromaDB.
- Perform semantic similarity search.
- Retrieve Top-K relevant documents.
- Filter search results using metadata.
- Add, update, upsert and delete documents.
- Persist data between application restarts.
- Build a complete semantic search engine.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Ollama | Local embedding generation |
| Nomic Embed Text | Embedding model |
| ChromaDB | Vector database |
| NumPy | Numerical operations and vector handling |

## Project Structure

```text
phase-3-vector-database/
│
├── README.md
├── LEARNINGS.md
│
├── chroma_setup.py
├── add_documents.py
├── semantic_search_chroma.py
├── update_metadata.py
├── document_management.py
├── persistence_test.py
├── chroma_search_engine.py
│
└── chroma_db/
    └── chroma.sqlite3
```

**Note:** The `chroma_db/` folder is generated automatically when the application runs. It should not be committed to GitHub.

## Prerequisites

Make sure you have:

- Python installed.
- An active Python virtual environment.
- Ollama installed and running.
- Nomic Embed Text model downloaded.

Download the embedding model:

```bash
ollama pull nomic-embed-text
```

Install project dependencies from the project root:

```bash
pip install -r requirements.txt
```

If ChromaDB is not installed:

```bash
pip install chromadb
```

## How the System Works

```text
             Documents
                 |
                 v
          Ollama Embedding
                 |
                 v
          Document Vectors
                 |
                 v
             ChromaDB
                 |
                 |
User Query      |
     |          |
     v          |
Ollama Query Embedding
     |
     v
ChromaDB Similarity Search
     |
     v
 Metadata Filtering
     |
     v
  Top-K Results
     |
     v
 Relevant Documents
```

### Workflow

1. Documents are converted into embeddings using Ollama.
2. Embeddings, document text and metadata are stored in ChromaDB.
3. The user's query is converted into an embedding.
4. ChromaDB compares the query vector with stored document vectors.
5. Similar documents are retrieved based on cosine distance.
6. Metadata filters can restrict the search to a particular category.
7. The application displays the most relevant Top-K results.

## Running the Project

Run commands from the main project root.

### 1. Initialize ChromaDB

```bash
python phase-3-vector-database/chroma_setup.py
```

### 2. Add documents

```bash
python phase-3-vector-database/add_documents.py
```

### 3. Perform semantic search

```bash
python phase-3-vector-database/semantic_search_chroma.py
```

### 4. Update document metadata

```bash
python phase-3-vector-database/update_metadata.py
```

### 5. Test document management

```bash
python phase-3-vector-database/document_management.py
```

### 6. Verify persistence

```bash
python phase-3-vector-database/persistence_test.py
```

### 7. Run the complete search engine

```bash
python phase-3-vector-database/chroma_search_engine.py
```

## Example Searches

### Example 1: Search without category filtering

**Query:**

```text
How can I cache frequently requested API responses?
```

**Category:** `all`

**Expected top result:**

```text
Redis is an in-memory database used for caching API responses.
```

### Example 2: Search using metadata filtering

**Query:**

```text
Which framework can build APIs?
```

**Category:** `framework`

**Results:**

1. FastAPI
2. Flask

### Example 3: Search DevOps documents

**Query:**

```text
How can I run applications in containers?
```

**Category:** `devops`

**Results:**

1. Docker
2. GitHub Actions

## Features Implemented

- [x] ChromaDB installation and configuration.
- [x] Persistent database connection.
- [x] Collection