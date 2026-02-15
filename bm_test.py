# test_bm25_whoosh.py
# Run: python test_bm25_whoosh.py
# Make sure config.BM25_INDEX points to your Whoosh index directory.

import os
from whoosh import index
from whoosh.qparser import QueryParser

import config


def test_whoosh_bm25(index_dir: str, queries: list[str], k: int = 5):
    if not os.path.exists(index_dir):
        raise FileNotFoundError(f"Index directory not found: {index_dir}")

    ix = index.open_dir(index_dir)

    print(f"\nOpened Whoosh index at: {index_dir}")
    print(f"Schema fields: {list(ix.schema.names())}")

    with ix.searcher() as searcher:
        parser = QueryParser("text_for_embedding", ix.schema)

        for q in queries:
            print("\n" + "=" * 80)
            print(f"QUERY: {q}")

            whoosh_q = parser.parse(q)
            results = searcher.search(whoosh_q, limit=k)

            print(f"Hits: {len(results)} (showing top {min(k, len(results))})")

            for i, r in enumerate(results, start=1):
                # r.score is BM25F score
                url = r.get("url", "")
                title = r.get("title", "")
                text = r.get("text_for_embedding", "")

                snippet = (text[:200] + "...") if len(text) > 200 else text

                print(f"\nRank {i} | score={r.score:.4f}")
                if title:
                    print(f"Title: {title}")
                if url:
                    print(f"URL:   {url}")
                print(f"Snippet: {snippet}")


if __name__ == "__main__":
    TEST_QUERIES = [
        "payment methods accepted",
    ]

    test_whoosh_bm25(config.BM25_INDEX, TEST_QUERIES, k=5)
