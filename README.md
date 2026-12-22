# AI Semantic Search and RAG Chatbot

An end-to-end AI engineering project focused on building an intelligent semantic search engine and Retrieval-Augmented Generation (RAG) chatbot using Python, Ollama, vector embeddings, vector databases, and Large Language Models (LLMs).

The project explores how AI systems understand text meaning, retrieve relevant information, and generate context-aware answers.

## Project Objectives

- Understand how vector embeddings represent text numerically.
- Implement semantic similarity using cosine similarity.
- Build a semantic search engine from scratch.
- Store and retrieve embeddings using vector databases.
- Develop a complete Retrieval-Augmented Generation pipeline.
- Build an AI chatbot that answers questions using custom documents.
- Explore advanced retrieval and optimization techniques.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Ollama | Run AI models locally |
| Nomic Embed Text | Generate text embeddings |
| NumPy | Numerical and vector operations |
| ChromaDB | Vector database |
| LangChain | RAG orchestration |
| Flask | Backend application |
| LLMs | Context-aware answer generation |

## Project Roadmap

### Phase 1: AI Semantic Search
**Status: In Progress**

- [x] Generate vector embeddings using Ollama.
- [x] Understand embedding dimensions.
- [x] Implement cosine similarity.
- [x] Explore similarity between different text inputs.

[View Phase 1 Documentation](./phase-1-ai-semantic-search/README.md)

### Phase 2: Semantic Search Engine
**Status: Not Started**

- [ ] Create a document collection.
- [ ] Generate document embeddings.
- [ ] Implement semantic search.
- [ ] Retrieve Top-K relevant documents.
- [ ] Rank documents based on similarity.

[View Phase 2](./phase-2-semantic-search-engine/)

### Phase 3: Vector Database
**Status: Not Started**

- [ ] Understand vector database architecture.
- [ ] Integrate ChromaDB.
- [ ] Store embeddings persistently.
- [ ] Perform similarity searches.
- [ ] Implement metadata filtering.

[View Phase 3](./phase-3-vector-database/)

### Phase 4: RAG Pipeline
**Status: Not Started**

- [ ] Load documents.
- [ ] Implement document chunking.
- [ ] Generate and store embeddings.
- [ ] Retrieve relevant context.
- [ ] Connect retrieved context with an LLM.
- [ ] Generate context-aware answers.

[View Phase 4](./phase-4-rag-pipeline/)

### Phase 5: AI Chatbot
**Status: Not Started**

- [ ] Build Flask backend.
- [ ] Create chatbot interface.
- [ ] Integrate vector database.
- [ ] Connect LLM with RAG pipeline.
- [ ] Implement conversational interaction.

[View Phase 5](./phase-5-ai-chatbot/)

### Phase 6: Advanced RAG
**Status: Not Started**

- [ ] Implement reranking.
- [ ] Improve retrieval accuracy.
- [ ] Implement advanced retrieval strategies.
- [ ] Evaluate RAG performance.
- [ ] Optimize response quality and latency.

[View Phase 6](./phase-6-advanced-rag/)

## Project Architecture

The intended overall workflow:

1. Documents are loaded into the application.
2. Documents are converted into vector embeddings.
3. Embeddings are stored in a vector database.
4. Users submit natural-language questions.
5. Relevant documents are retrieved through similarity search.
6. Retrieved context is passed to an LLM.
7. The LLM generates an answer based on the retrieved information.

## Running the Project

Prerequisites:
- Python
- Ollama
- Git

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the embedding model:

```bash
ollama pull nomic-embed-text
```

Refer to individual phase README files for implementation and execution instructions.

## Learning Outcomes

By completing this project, I aim to develop practical understanding of:

- Embedding models and vector representations.
- Cosine similarity and semantic search.
- Approximate Nearest Neighbor (ANN) search.
- Vector databases.
- Retrieval-Augmented Generation.
- LLM application development.
- AI application architecture.

## Development Approach

This project is developed incrementally, with each phase focusing on understanding, implementing, testing, and documenting individual AI engineering concepts.

Each phase contains its own README, implementation files, and learning objectives.

---

**Project:** AI Semantic Search and RAG Chatbot

**Language:** Python

**Development:** Hands-on AI Engineering Project
