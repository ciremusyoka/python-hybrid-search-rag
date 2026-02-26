from langchain_openai import ChatOpenAI
from retrieval_pipe import retrieve
from utils.query_prompt import DIRECT_PROMPT, COMPARISON_PROMPT

def _format_chunks(chunks):
    """Format a list of (Document, score) tuples into a context string."""
    parts = []
    for i, (doc, score) in enumerate(chunks, 1):
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[Chunk {i} | Source: {source}]\n{doc.page_content}")
    return "\n\n".join(parts)


def generate(user_query: str, k: int = 5, alpha: float = 0.5) -> str:
    """
    Full RAG pipeline: retrieve relevant chunks then generate an answer.

    Handles both direct and comparison queries:
      - Direct: single context block → single answer
      - Comparison: per-company context blocks → structured comparison
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Step 1: Retrieve
    results = retrieve(user_query, k=k, alpha=alpha)

    # Step 2: Build prompt based on result type
    if isinstance(results, dict):
        # Comparison: results is {company: [(doc, score), ...]}
        context_parts = []
        for company, chunks in results.items():
            company_context = _format_chunks(chunks)
            context_parts.append(f"### {company}\n{company_context}")
        context = "\n\n".join(context_parts)
        prompt = COMPARISON_PROMPT.format(context=context, question=user_query)
    else:
        # Direct: results is [(doc, score), ...]
        context = _format_chunks(results)
        prompt = DIRECT_PROMPT.format(context=context, question=user_query)

    # Step 3: Generate
    print(f"\n{'='*60}")
    print("Generating answer...")
    print(f"{'='*60}\n")

    response = llm.invoke(prompt)
    answer = response.content

    print(answer)
    return answer


if __name__ == "__main__":
    query = input("Enter your question: ")
    generate(query)
