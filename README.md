# Semantic Search System with Fuzzy Clustering and Semantic Cache

## Overview

This project implements a **lightweight semantic search system** for the **20 Newsgroups dataset**.  
The system retrieves relevant documents based on **semantic meaning rather than keyword matching**.

It combines:

- **Sentence embeddings** for semantic understanding
- **FAISS vector database** for efficient similarity search
- **Fuzzy clustering** to capture overlapping topics
- **Custom semantic cache** to avoid redundant computation
- **FastAPI service** to expose the system as a live API

The project demonstrates practical **AI engineering concepts including vector search, clustering, caching, and API deployment**.

---

## Dataset

The project uses the **20 Newsgroups dataset**, which contains approximately **20,000 news posts** categorized into **20 discussion topics**.

Example categories include:
    
    alt.atheism
    comp.graphics
    comp.sys.mac.hardware
    rec.autos
    rec.sport.baseball
    sci.space
    talk.politics.guns
    talk.religion.misc


Each document is cleaned and processed before generating embeddings.

Dataset Source:  
https://archive.ics.uci.edu/dataset/113/twenty+newsgroups

---

## System Architecture

The system follows the pipeline below:

    Dataset
    ↓
    Text Cleaning
    ↓
    Embedding Generation
    ↓
    Vector Database (FAISS)
    ↓
    Fuzzy Clustering
    ↓
    Semantic Cache
    ↓
    FastAPI API Service


Each stage contributes to efficient semantic search and improved query handling.

---

## Core Components

### 1. Embedding Generation

Documents are converted into numerical vectors using the **Sentence Transformers model**:
  
    sentence-transformers/all-MiniLM-L6-v2      


This model generates **384-dimensional embeddings** that capture semantic meaning.

These embeddings allow similarity comparison between queries and documents.

---

### 2. Vector Database (FAISS)

The system uses **FAISS (Facebook AI Similarity Search)** as the vector database.

FAISS enables fast similarity search across thousands of document embeddings.

Workflow:

1. A query is converted into an embedding.
2. FAISS searches for the most similar document vectors.
3. The corresponding documents are returned as results.

---

### 3. Fuzzy Clustering

Instead of assigning documents to a single topic, the system uses **Fuzzy C-Means clustering**.

This allows documents to belong to **multiple clusters with different probabilities**.

Example:

    Document A
    
    Cluster 3 → 0.62
    Cluster 7 → 0.28
    Cluster 2 → 0.10


This better reflects real-world discussions where topics overlap.

Cluster information is also used to help improve cache efficiency.

---

### 4. Semantic Cache

Traditional caches only work when queries are **identical**.

This project implements a **semantic cache** that detects similar queries using embedding similarity.

Example:
    
    Query 1: gun control laws
    Query 2: firearm regulation debate


Even though the wording differs, the system can detect semantic similarity and reuse cached results.

Cache workflow:

    Query
    ↓
    Embedding
    ↓
    Compare with cached query embeddings
    ↓
    Cosine similarity check
    ↓
    Cache hit or miss


This reduces redundant vector searches and improves performance.

---

### 5. FastAPI Service

The system is exposed as a **FastAPI web service**.

Users can send queries via HTTP requests and receive semantically relevant documents.

---

## API Endpoints

### POST `/query`

Submit a natural language query.

Example request:

    {
      "query": "gun ownership debate"
    }
  

Example response:

    
    {
      "query": "gun ownership debate",
      "cache_hit": false,
      "matched_query": null,
      "similarity_score": null,
      "result": "...retrieved newsgroup posts...",
      "dominant_cluster": 4
    }

GET /cache/stats

Returns statistics about the semantic cache.

Example response:

    {
      "total_entries": 5,
      "hit_count": 2,
      "miss_count": 3,
      "hit_rate": 0.4
    }

DELETE /cache

Clears the semantic cache and resets statistics.

Example response:

    {
      "message": "Cache cleared"
    }

Project Structure
    
    semantic-search-system
    │
    ├── models
    │   ├── faiss.index
    │   ├── documents.pkl
    │   ├── cluster_centers.npy
    │   └── cluster_membership.npy
    │
    ├── src
    │   ├── api
    │   │   └── main.py
    │   │
    │   ├── ingestion
    │   │   └── load_dataset.py
    │   │
    │   ├── embeddings
    │   │   └── embedder.py
    │   │
    │   ├── vectorstore
    │   │   └── faiss_store.py
    │   │
    │   ├── clustering
    │   │   └── fuzzy_cluster.py
    │   │
    │   └── cache
    │       └── semantic_cache.py
    │
    ├── requirements.txt
    └── README.md

Installation

Clone the repository:
    
    git clone <repository-url>
    cd semantic-search-system

Create a virtual environment:

    python -m venv venv

Activate the environment:

Windows:

    venv\Scripts\activate

Install dependencies:

    pip install -r requirements.txt

Running the API

Start the FastAPI server:

    uvicorn src.api.main:app --reload

The API will start at:

    http://127.0.0.1:8000

Open the interactive API documentation:

    http://127.0.0.1:8000/docs

You can test all API endpoints directly from this interface.

---
Technologies Used

- Python
- FastAPI
- FAISS

- Sentence Transformers

- NumPy

- Scikit-learn

- Scikit-fuzzy

Key Features

- Semantic document retrieval

- Vector database powered by FAISS

- Fuzzy clustering for overlapping topics

- Custom semantic cache implementation

- REST API using FastAPI

- Efficient query reuse through embedding similarity

