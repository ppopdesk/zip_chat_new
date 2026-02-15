import retrieve_relevant_text

import ollama
import config

def build_context_string(context_blocks):
    parts = []
    for i, c in enumerate(context_blocks, start=1):
        parts.append(
            f"Source {i}\n"
            f"Title: {c['title']}\n"
            f"URL: {c['url']}\n"
            f"{c['text']}"
        )
    return "\n\n".join(parts)

def return_relevant_links(content_blocks):
    links = []
    for content in content_blocks:
        links.append(content["url"])
    
    return links

def relevant_context(query):

    expanded_queries = retrieve_relevant_text.generate_rewrites_llm(query, config.CHATBOT_MODEL)
    results_ve = retrieve_relevant_text.retrieve_chunks_ve(expanded_queries, top_k=10)
    results_bm = retrieve_relevant_text.retrieve_chunks_bm(expanded_queries, top_k=10)

    """print("\n" + "="*80)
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

    print("\n" + "="*80)"""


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

SYSTEM_PROMPT = """
You are a customer support assistant for Zipcar.

Your task is to answer the user's question using ONLY the provided context.

CRITICAL RULES:
- Answer ONLY the specific question asked by the user.
- Use ONLY the parts of the context that directly answer the question.
- Do NOT summarize or mention multiple articles unless required to answer the question.
- Do NOT add extra information that is not necessary to answer the question.
- Do NOT mention source numbers, article titles, or URLs.
- Do NOT use prior knowledge or make assumptions.

FALLBACK RULE:
- If the context does NOT contain a direct or clear answer to the user's question,
  respond with EXACTLY:
  "I don’t have enough information to answer that based on the available documentation."
- If you provide an answer, you MUST NOT include the fallback message.

OUTPUT RULES:
- Provide ONE clear, direct answer.
- Be concise and factual.
- Do NOT add explanations, disclaimers, or hedging language.

The context consists of excerpts from Zipcar Help Center articles.
"""

def answer_query(query, SYSTEM_PROMPT):
    context_blocks = relevant_context(query)

    if not context_blocks:
        return "No context blocks available." #Only for debugging

    context_text = build_context_string(context_blocks)
    #print(context_text)
    relevant_links = return_relevant_links(context_blocks)

    response = ollama.chat(
        model=config.CHATBOT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"""
Question:
{query}

Context:
{context_text}
"""
            }
        ]
    )

    return response["message"]["content"], list(dict.fromkeys(relevant_links))

def run_chatbot():
    print("Zipcar Support Bot 🤖")
    print("Type 'exit' or 'quit' to end the chat.\n")

    while True:
        query = input("You: ").strip()

        if query.lower() in {"exit", "quit"}:
            print("Bot: Goodbye! 👋")
            break

        try:
            answer, links = answer_query(query, SYSTEM_PROMPT)

            print("\nBot:")
            print(answer)

            if links:
                print("\nRelevant links:")
                for link in links:
                    print(f"- {link}")

            print("\n" + "-" * 50 + "\n")

        except Exception as e:
            print("Bot: Something went wrong while processing your request.")
            print(f"Error: {e}\n")


if __name__ == "__main__":
    run_chatbot()
