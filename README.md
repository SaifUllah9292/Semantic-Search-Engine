# Tiny Semantic Search

## What is it?
A command-line semantic search engine over 20 documents. Instead of matching keywords, it understands the *meaning* of your query and returns the most relevant sentences.

## How embeddings work
An embedding model converts text into a list of numbers (a vector). Sentences with similar meanings produce vectors that point in similar directions in high-dimensional space.

## What is cosine similarity?
Cosine similarity measures the angle between two vectors:
- Score of **1.0** → identical direction (very similar meaning)
- Score of **0.0** → perpendicular (unrelated)
- Score of **-1.0** → opposite direction (opposite meaning)

Formula: `cos(θ) = (A · B) / (|A| × |B|)`

## How semantic search works
```
User Query → Embedding → Compare vs all document embeddings → Sort by score → Return top results
```

## Installation
```bash
pip install -r requirements.txt
```

## Environment variables
Copy `.env.example` to `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=sk-...
```

## How to run
```bash
python main.py
```

Embeddings are generated once and cached in `data/documents.json`. Subsequent runs load from cache.

## Example query
```
Enter your query:
> technologies for web development
```

## Example result
```
Top Results
-----------
1. JavaScript is widely used for web development.
   Similarity: 0.9123

2. React is a JavaScript library for building user interfaces.
   Similarity: 0.8741

3. Node.js allows JavaScript to run on the server.
   Similarity: 0.8102
```

## Future improvements
- Add more documents and categories
- Support adding documents at runtime
- Replace JSON cache with a vector database (e.g. Chroma, Pinecone)
- Build a web UI with FastAPI + React
