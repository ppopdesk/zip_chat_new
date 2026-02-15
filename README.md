# Zipcar Hybrid RAG Chatbot Framework

A local Hybrid Retrieval-Augmented Generation (RAG) chatbot framework that answers customer-support questions by retrieving and grounding answers in documentation. It combines **semantic retrieval** (vector embeddings) with **lexical retrieval** (BM25) for robust document matching. The repo is tested with Zipcar Help Center FAQs, but the code is domain-agnostic and can be adapted to other documentation sources.

## Architecture

### Data Processing Pipeline
1. Zipcar FAQ pages (source)
2. Scraping & cleaning
3. Chunking documents

### Hybrid Retrieval System
- **Vector Retrieval**: Compute embeddings (nomic-embed-text via Ollama) and store vectors in LanceDB
- **Lexical Retrieval**: Build and query BM25 index for keyword-based matching
- **Ensemble**: Combine results from both retrieval methods for improved recall and relevance

### Serving
- FastAPI retrieval + chat API
- Web UI (browser)

## Example

The chatbot answers questions like:

> Does Zipcar accept prepaid cards?

It returns a grounded answer and links to the relevant Help Center articles used as sources.

## Quickstart

1. Install Python dependencies

```bash
pip install -r requirements.txt
```

2. Collect article links (from the sitemap)

```bash
python link_save.py
```

3. Scrape and prepare documents

```bash
python data_scrap.py
```

This generates `zipcar_articles.jsonl`.

4. Build the BM25 index

```bash
python bm_test.py
```

This creates the `bm_index/` directory with the BM25 index for lexical retrieval.

5. Create vector embeddings + BM25 indexing and and persist to local database.

```bash
python vector_embeddings.py
```

This creates the `zipcar_lancedb/` directory for semantic retrieval and `bm_index/` for keyword matching.

6. Start the frontend (in a new terminal)

```bash
cd static
python -m http.server 8001
```

7. Start the backend API (in another terminal)

```bash
uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

8. Open the UI

http://127.0.0.1:8001/chatbot.html

You can now ask Zipcar-related questions and receive source-backed answers. The system automatically combines semantic and lexical retrieval for optimal results.

## Notes

- Runs fully locally (no external LLM API required).
- **Hybrid retrieval**: Combines BM25 keyword matching and semantic embeddings for robust document retrieval. This hybrid approach captures both exact keyword matches and semantic similarities.
- Zipcar data is only used for testing/demo; replace scraping logic to adapt to other sites.
- Both the BM25 index and vector store persist locally, enabling fast and efficient retrieval at query time.
