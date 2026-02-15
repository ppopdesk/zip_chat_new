import embedding_helper_funcs
import config

import requests
import numpy as np
import lancedb
import ollama

from whoosh import index
from whoosh.qparser import QueryParser

def generate_rewrites_llm(query: str, model: str, n: int = 5) -> list[str]:
    prompt = f"""
Rewrite the user query into {n} alternative search queries that match Help Center article titles/phrasing.
Keep each rewrite short (3-10 words), specific, and varied.
Do NOT answer the question. Only output rewrites, one per line.

User query: {query}
""".strip()

    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2}
    )

    lines = [l.strip("-• \t") for l in resp["message"]["content"].splitlines()]
    lines = [l for l in lines if l]
    # include original + dedupe
    out = [query.strip()]
    for l in lines:
        if l not in out:
            out.append(l)
    return out


def embed_query(query: str) -> np.ndarray:
    return embedding_helper_funcs.ollama_embed([query], config.EMBEDDING_URL, config.EMBEDDING_MODEL)[0]


db = lancedb.connect(config.DB_DIR)
table = db.open_table(config.TABLE_NAME)
def retrieve_chunks_ve(expanded_queries, top_k: int = 10, per_query_k: int | None = None):

    if per_query_k is None:
        per_query_k = top_k

    pooled = {}  # id -> (best_dist, result_dict)

    for exp_query in expanded_queries:
        query_vector = embed_query(exp_query)

        results = (
            table.search(query_vector)
            .distance_type("cosine")
            .limit(per_query_k)
            .to_list()
        )

        for r in results:
            dist = r.get("_distance", None)
            if dist is None:
                continue

            chunk_id = r.get("id", None)

            # Keep best (lowest) distance per chunk id
            if chunk_id and (chunk_id not in pooled or dist < pooled[chunk_id][0]):
                pooled[chunk_id] = (dist, r)

    # Sort globally by smallest distance
    sorted_items = sorted(pooled.values(), key=lambda x: x[0])

    # Append _distance field
    return [r for _, r in sorted_items[:top_k]]


def retrieve_chunks_bm(expanded_queries, top_k: int = 10, per_query_k: int | None = None):
    """
    BM25 (Whoosh): return top_k chunks globally across all expanded queries.
    Higher BM25 score is better.
    Dedupes by chunk id and keeps the best score per id.
    """
    if per_query_k is None:
        per_query_k = top_k

    ix = index.open_dir(config.BM25_INDEX)
    pooled = {}  # id -> (best_score, result_dict)

    with ix.searcher() as searcher:
        parser = QueryParser("text_for_embedding", ix.schema)

        for exp_query in expanded_queries:
            q = parser.parse(exp_query)
            hits = searcher.search(q, limit=per_query_k)

            for h in hits:
                chunk_id = h.get("id", "")
                if not chunk_id:
                    continue

                score = float(h.score)

                r = {
                    "id": chunk_id,
                    "url": h.get("url", ""),
                    "title": h.get("title", ""),
                    "text_for_embedding": h.get("text_for_embedding", ""),
                }

                # keep best (highest) BM25 score per chunk id
                if chunk_id not in pooled or score > pooled[chunk_id][0]:
                    pooled[chunk_id] = (score, r)

    # sort globally by highest score
    sorted_items = sorted(pooled.values(), key=lambda x: x[0], reverse=True)

    # return with score attached
    return [{**r, "_bm25_score": score} for score, r in sorted_items[:top_k]]

def combine_results(results_ve, results_bm, k: int = 10, rrf_k: int = 50):
    """
    Combine vector + BM25 results using:
        (1 - norm_cosine_dist) / (rrf_k + rank_ve) + norm_bm25 / (rrf_k + rank_bm)

    Assumptions:
    - results_ve: list of dicts from LanceDB, each has: "url" and "_distance" (cosine distance, LOWER is better)
    - results_bm: list of dicts from Whoosh wrapper, each has: "url" and "_bm25_score" (HIGHER is better)

    Returns:
    - list of merged items sorted by combined_score desc (top k)
    """

    def minmax_norm(values):
        if not values:
            return []
        vmin, vmax = min(values), max(values)
        if vmax == vmin:
            return [0.5] * len(values)
        return [(v - vmin) / (vmax - vmin) for v in values]

    # --- Normalize vector distances (lower better) -> similarity in [0,1]
    ve_dists = [r["_distance"] for r in results_ve if "_distance" in r]
    ve_norm_dist = minmax_norm(ve_dists)

    ve_entries = []
    for idx, r in enumerate(results_ve):
        if "_distance" not in r:
            continue
        rank_ve = idx + 1
        norm_dist = ve_norm_dist[len(ve_entries)]  # aligned to filtered list
        ve_entries.append((r, rank_ve, norm_dist))

    # --- Normalize BM25 scores (higher better) in [0,1]
    bm_scores = [r["_bm25_score"] for r in results_bm if "_bm25_score" in r]
    bm_norm = minmax_norm(bm_scores)

    bm_entries = []
    for idx, r in enumerate(results_bm):
        if "_bm25_score" not in r:
            continue
        rank_bm = idx + 1
        norm_bm = bm_norm[len(bm_entries)]  # aligned to filtered list
        bm_entries.append((r, rank_bm, norm_bm))

    # --- Merge by URL (article-level)
    merged = {}  # url -> best record of (combined_score, payload)

    # Add VE contributions
    for r, rank_ve, norm_dist in ve_entries:
        url = r.get("url", "")
        if not url:
            continue
        ve_sim = 1.0 - norm_dist
        score = ve_sim / (rrf_k + rank_ve)

        payload = merged.get(url, {"combined_score": 0.0})
        payload.update({
            "url": url,
            "title": r.get("title", payload.get("title", "")),
            "text_for_embedding": r.get("text_for_embedding", payload.get("text_for_embedding", "")),
            "_rank_ve": rank_ve,
            "_ve_distance": r.get("_distance"),
            "_ve_norm_dist": norm_dist,
            "_ve_sim": ve_sim,
        })
        payload["combined_score"] = payload.get("combined_score", 0.0) + score
        merged[url] = payload

    # Add BM contributions
    for r, rank_bm, norm_bm in bm_entries:
        url = r.get("url", "")
        if not url:
            continue
        score = norm_bm / (rrf_k + rank_bm)

        payload = merged.get(url, {"combined_score": 0.0})
        payload.update({
            "url": url,
            "title": r.get("title", payload.get("title", "")),
            "text_for_embedding": r.get("text_for_embedding", payload.get("text_for_embedding", "")),
            "_rank_bm": rank_bm,
            "_bm25_score": r.get("_bm25_score"),
            "_bm25_norm": norm_bm,
        })
        payload["combined_score"] = payload.get("combined_score", 0.0) + score
        merged[url] = payload

    # --- Sort by combined score desc and return top-k
    out = sorted(merged.values(), key=lambda x: x["combined_score"], reverse=True)
    return out[:k]
