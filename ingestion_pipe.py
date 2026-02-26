from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder
from dotenv import load_dotenv
import os, uuid
from typing import List
from constants import EMBEDDING_MODEL_NAME, INDEX_NAME, BM25_PARAMS_PATH, URL_INDICATORS
from utils.clean_document import clean_document

load_dotenv()

def load_documents(docs_path="docs") -> List[Document]:
    """Load all text files from docs directory"""
    print(f"Loading paths from docs {docs_path}")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create one")
    
    loader = DirectoryLoader(
        path=docs_path,  # path
        glob= "*.txt",  # Load all files with .txt
        loader_cls=TextLoader,  #By passing TextLoader, you are explicitly telling LangChain: "For every file you find, use the TextLoader to read it"
        loader_kwargs={'autodetect_encoding': True}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt file found in {docs_path}. Please add files")
    
    return documents

def split_text_to_docs(text: str, metadata: dict, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    # Hierarchical separators — tries to split by the first, then second, etc.
    # Using ". " instead of "." to avoid splitting on abbreviations and decimals
    separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        is_separator_regex=False
    )

    # Use create_documents to automatically wrap the splits in Document objects
    # and inject the parent metadata into every single chunk.
    return splitter.create_documents([text], metadatas=[metadata])


def split_documents(documents: List[Document]) -> List[Document]:
    all_chunks = []
    total_before_filter = 0

    for doc in documents:
        cleaned_doc = clean_document(doc)

        original_len = len(doc.page_content)
        cleaned_len = len(cleaned_doc.page_content)
        removed_pct = ((original_len - cleaned_len) / original_len * 100) if original_len > 0 else 0

        print(
            f"Cleaned '{doc.metadata.get('source', 'unknown')}': "
            f"{original_len} -> {cleaned_len} chars ({removed_pct:.1f}% removed)"
        )

        chunks = split_text_to_docs(cleaned_doc.page_content, metadata = cleaned_doc.metadata)

        for chunk_index, chunk in enumerate(chunks):
            total_before_filter += 1
            stripped = chunk.page_content.strip()

            # 2. Quality Filter: Remove very short/junk chunks
            if len(stripped) < 60:
                continue

            # 3. Quality Filter: Remove chunks where URLs make up >30% of content
            url_char_count = sum(len(ind) for ind in URL_INDICATORS if ind in stripped)
            if url_char_count > 0 and stripped.count("http") >= 2 and url_char_count / len(stripped) > 0.3:
                continue

            # Skip chunks that are mostly numbers/special characters (tables, data artifacts)
            alpha_ratio = sum(c.isalpha() or c.isspace() for c in stripped) / len(stripped)
            if alpha_ratio < 0.5:
                continue

            # Re-assign cleaned content and add chunk index metadata
            chunk.page_content = stripped
            chunk.metadata["chunk_index"] = chunk_index
            all_chunks.append(chunk)

    filtered_count = total_before_filter - len(all_chunks)
    print(f"Chunking complete: kept {len(all_chunks)} chunks, filtered out {filtered_count}")

    return all_chunks


def get_vector_store(index_name: str = INDEX_NAME) -> PineconeVectorStore:
    """Create Pinecone index if it doesn't exist and return a LangChain vector store."""
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    if not pc.has_index(index_name):
        print(f"Creating Pinecone index '{index_name}'...")
        pc.create_index(
            name=index_name,
            dimension=1536, # Matches OpenAI/Dense embeddings
            metric="dotproduct",  # REQUIRED for hybrid search
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Index '{index_name}' created.")
    else:
        print(f"Index '{index_name}' already exists.")

        # check to make sure an existing index is compatible
        desc = pc.describe_index(index_name)
        if desc.metric != "dotproduct":
            print(f"WARNING: Index '{index_name}' exists but uses {desc.metric}. Hybrid search requires dotproduct.")

    index = pc.Index(index_name)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL_NAME)

    return PineconeVectorStore(index=index, embedding=embeddings)


def ingest_docs(docs_path: str = "docs") -> tuple[PineconeVectorStore, BM25Encoder]:
    """Load docs, split them, and upsert dense+sparse vectors to Pinecone."""
    vector_store = get_vector_store()
    index = vector_store.index

    # Check if the index already has vectors
    stats = index.describe_index_stats()
    vector_count = stats.get("total_vector_count", 0)

    if vector_count > 0:
        print(f"Store already has {vector_count} vectors, skipping ingestion.")
        bm25 = BM25Encoder().load(BM25_PARAMS_PATH)
        return vector_store, bm25

    # Store is empty — load, split, and upsert
    documents = load_documents(docs_path)
    chunks = split_documents(documents)
    corpus = [chunk.page_content for chunk in chunks]

    # Fit BM25 sparse encoder on the corpus and save for reuse
    bm25 = BM25Encoder()
    bm25.fit(corpus)
    bm25.dump(BM25_PARAMS_PATH)
    print(f"BM25 encoder fitted and saved to {BM25_PARAMS_PATH}")

    # Generate dense embeddings via OpenAI
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL_NAME)
    dense_vectors = embeddings.embed_documents(corpus)

    # Generate sparse embeddings via BM25
    sparse_vectors = bm25.encode_documents(corpus)

    # Build and upsert vectors with both dense + sparse values
    print(f"Upserting {len(chunks)} vectors (dense + sparse) to Pinecone...")
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch_end = min(i + batch_size, len(chunks))
        vectors = []
        for j in range(i, batch_end):
            vectors.append({
                "id": str(uuid.uuid4()),
                "values": dense_vectors[j],
                "sparse_values": sparse_vectors[j],
                "metadata": {
                    "text": chunks[j].page_content,
                    **chunks[j].metadata,
                },
            })
        index.upsert(vectors=vectors)

    print("Ingestion complete.")
    return vector_store, bm25
