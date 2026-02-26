import json
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from ingestion_pipe import ingest_docs
from utils.query_prompt import QUERY_PROCESSOR_PROMPT
from utils.rrf import reciprocal_rank_fusion
from typing import List
from constants import EMBEDDING_MODEL_NAME


def expand_query(user_query: str) -> dict:
    """Use LLM to classify and expand the user query into multiple search queries."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = QUERY_PROCESSOR_PROMPT.format(user_query=user_query)
    response = llm.invoke(prompt)

    try:
        return json.loads(response.content)
    except json.JSONDecodeError:
        # Fallback: strip markdown backticks and retry
        cleaned = response.content.strip().strip("```json").strip("```").strip()
        return json.loads(cleaned)


def hybrid_search(query: str, index, bm25, embeddings, k: int = 10, alpha: float = 0.5, source_filter: str = None) -> List[Document]:
    """
    Run a single hybrid query against Pinecone and return Documents.

    alpha: 1.0 = pure semantic, 0.0 = pure keyword, 0.5 = equal mix
    source_filter: if provided, only retrieve chunks from this source file (e.g. "docs/Google.txt")
    """
    # Dense embedding for the query
    dense_query = embeddings.embed_query(query)

    # Sparse embedding for the query
    sparse_query = bm25.encode_queries(query)

    # Scale by alpha
    scaled_dense = [v * alpha for v in dense_query]
    scaled_sparse = {
        "indices": sparse_query["indices"],
        "values": [v * (1 - alpha) for v in sparse_query["values"]],
    }

    query_params = {
        "vector": scaled_dense,
        "sparse_vector": scaled_sparse,
        "top_k": k,
        "include_metadata": True,
    }

    if source_filter:
        query_params["filter"] = {"source": {"$eq": source_filter}}

    results = index.query(**query_params)

    # Convert Pinecone matches to LangChain Documents
    docs = []
    for match in results["matches"]:
        metadata = match["metadata"].copy()
        text = metadata.pop("text", "")
        metadata["id"] = match["id"]
        metadata["score"] = match["score"]
        docs.append(Document(page_content=text, metadata=metadata))

    return docs


def _print_results(label: str, results, k: int):
    """Print a ranked list of (Document, score) tuples."""
    print(f"\n{'='*60}")
    print(f"{label} — Top {min(k, len(results))} results:")
    print(f"{'='*60}\n")

    for i, (doc, rrf_score) in enumerate(results[:k], 1):
        source = doc.metadata.get("source", "unknown")
        chunk_idx = doc.metadata.get("chunk_index", "?")
        print(f"--- Result {i} (RRF score: {rrf_score:.6f}) ---")
        print(f"Source: {source} | Chunk: {chunk_idx}")
        print(doc.page_content)
        print()


def retrieve(user_query: str, k: int = 5, alpha: float = 0.5):
    """
    Full retrieval pipeline:
      1. Ingest docs (skips if already populated)
      2. Expand user query via LLM
      3. Run hybrid search for each expanded query
      4. Fuse results with RRF
         - Direct: single global RRF ranking
         - Comparison: separate RRF ranking per company
    """
    vector_store, bm25 = ingest_docs()
    index = vector_store.index
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL_NAME)

    # Step 1: Expand the query
    print(f"\nOriginal query: {user_query}")
    expanded = expand_query(user_query)
    query_type = expanded["type"]
    print(f"Query type: {query_type}")

    if query_type == "direct":
        # --- DIRECT: single global RRF ---
        queries = expanded["queries"]
        print(f"Expanded into {len(queries)} queries:")
        for i, q in enumerate(queries, 1):
            print(f"  {i}. {q}")

        all_result_lists = []
        for q in queries:
            docs = hybrid_search(q, index, bm25, embeddings, k=k, alpha=alpha)
            all_result_lists.append(docs)

        fused = reciprocal_rank_fusion(all_result_lists)
        _print_results("Fused results", fused, k)
        return fused[:k]

    else:
        # --- COMPARISON: RRF per company ---
        company_results = {}

        for company, queries in expanded["queries"].items():
            source_path = f"docs/{company}.txt"
            print(f"\n[{company}] Expanded into {len(queries)} queries (filter: {source_path}):")
            for i, q in enumerate(queries, 1):
                print(f"  {i}. {q}")

            result_lists = []
            for q in queries:
                docs = hybrid_search(q, index, bm25, embeddings, k=k, alpha=alpha, source_filter=source_path)
                result_lists.append(docs)

            fused = reciprocal_rank_fusion(result_lists)
            company_results[company] = fused[:k]
            _print_results(f"{company}", fused, k)

        return company_results


if __name__ == "__main__":
    query = input("Enter your search query: ")
    retrieve(query)
