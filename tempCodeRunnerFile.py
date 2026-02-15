    expanded_queries = retrieve_relevant_text.generate_rewrites_llm(query, config.CHATBOT_MODEL)
    results_ve = retrieve_relevant_text.retrieve_chunks_ve(expanded_queries, top_k=10)
    results_bm = retrieve_relevant_text.retrieve_chunks_bm(expanded_queries, top_k=10)

    print("\n" + "="*80)
    print("VECTOR SEARCH RESULTS (lower distance = better)")
    print("="*80)

    for i, r in enumerate(results_ve, start=1):
        title = r.get("title", "NO TITLE")
        dist = r.get("_distance", None)
        print(f"Rank {i:2d} | dist={dist:.6f} | {title}")

    print("\n" + "="*80)
    print("BM25 RESULTS (higher score = better)")
    print("="*80)

    for i, r in enumerate(results_bm, start=1):
        title = r.get("title", "NO TITLE")
        score = r.get("_bm25_score", None)
        print(f"Rank {i:2d} | score={score:.6f} | {title}")

    print("\n" + "="*80)


    results = retrieve_relevant_text.combine_results(results_ve, results_bm, k=5)
    context_blocks = []
    for r in results:
        context_blocks.append({
            "score": r["combined_score"],
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "text": r.get("text_for_embedding", "")
        })
    return context_blocks