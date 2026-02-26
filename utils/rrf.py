from typing import List
from collections import defaultdict
from langchain_core.documents import Document


def reciprocal_rank_fusion(chunk_lists:List[List[Document]], k:int=60, max_rank:int=50):
    """
    Combine multiple ranked retrieval results using Reciprocal Rank Fusion (RRF).

    Args:
        chunk_lists (List[List[Document]]):
            A list of ranked document lists.
            Each inner list corresponds to results from one retriever or one query rewrite.

        k (int):
            RRF smoothing constant.
            Larger values reduce the impact of rank position.
            Typical values: 50–60.

        max_rank (int):
            Maximum rank depth to consider from each list.
            Prevents low-quality tail results from adding noise.

    Returns:
        List[Tuple[Document, float]]:
            Unique documents sorted by RRF score (highest first).
    """

    # Stores cumulative RRF score per unique chunk
    rrf_scores = defaultdict(float)

    # Maps unique chunk IDs → Document objects
    chunk_map = {}

    # Iterate over each retriever / query result list
    for chunks in chunk_lists:

        # Enumerate chunks with 1-based rank index
        for rank, chunk in enumerate(chunks[:max_rank], start=1):

            # Use a stable unique identifier for the chunk
            # Prefer metadata ID; fall back to content if missing
            chunk_id = chunk.metadata.get("id", chunk.page_content)

            # Store the document once (dict enforces uniqueness)
            chunk_map[chunk_id] = chunk

            # Apply the RRF formula: 1 / (k + rank)
            rrf_scores[chunk_id] += 1 / (k + rank)

    # Sort all unique chunks by their final RRF score (descending)
    fused_results = sorted(
        [(chunk_map[chunk_id], score) for chunk_id, score in rrf_scores.items()],
        key=lambda x: x[1],
        reverse=True
    )

    return fused_results