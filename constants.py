
#Sections to remove from Wikipedia documents
REMOVE_SECTIONS = [
    "References",
    "See also",
    "External links",
    "Further reading",
    "Notes",
    "Bibliography",
    "Sources",
    "Footnotes",
    "Citations",
]

EMBEDDING_MODEL_NAME = "text-embedding-3-small"
INDEX_NAME = "rag-index-1"
BM25_PARAMS_PATH = "bm25_params.json"

URL_INDICATORS = ["http://", "https://", "www.", "arxiv.org", "doi.org"]