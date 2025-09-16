import os
import asyncio
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Try to import FAISS vector store; handle environments where faiss-cpu isn't available
try:
    from langchain_community.vectorstores import FAISS  # type: ignore
    _FAISS_AVAILABLE = True
except Exception as _faiss_import_error:  # pragma: no cover
    FAISS = None  # type: ignore
    _FAISS_AVAILABLE = False

os.makedirs("data/faiss_index", exist_ok=True)


FAISS_INDEX_PATH = "data/faiss_index"

def _ensure_event_loop():
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

def create_faiss_index(text):
    """Split text, embed chunks, and store FAISS index.

    Raises RuntimeError when FAISS is unavailable.
    """
    if not _FAISS_AVAILABLE:
        raise RuntimeError(
            "FAISS is not installed. Install faiss-cpu or skip upload-based retrieval."
        )

    _ensure_event_loop()
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_text(text)

    embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_db = FAISS.from_texts(chunks, embedding_model)
    vector_db.save_local(FAISS_INDEX_PATH)
    return len(chunks)

def create_or_update_faiss_index(text, index_dir: str):
    """Create or update a FAISS index at a specific directory (e.g., per-user).

    Returns number of chunks added.
    """
    if not _FAISS_AVAILABLE:
        raise RuntimeError(
            "FAISS is not installed. Install faiss-cpu or skip upload-based retrieval."
        )

    os.makedirs(index_dir, exist_ok=True)
    _ensure_event_loop()
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_text(text)
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # If an index exists, load and append; otherwise create new
    if os.path.exists(os.path.join(index_dir, "index.pkl")):
        vector_db = FAISS.load_local(
            index_dir, embedding_model, allow_dangerous_deserialization=True
        )
        vector_db.add_texts(chunks)
    else:
        vector_db = FAISS.from_texts(chunks, embedding_model)

    vector_db.save_local(index_dir)
    return len(chunks)

def load_faiss_index(index_path: str = "data/faiss_index"):
    # If FAISS is unavailable, gracefully signal no index
    if not _FAISS_AVAILABLE:
        return None, None
    if not os.path.exists(os.path.join(index_path, "index.pkl")):
        return None, None

    _ensure_event_loop()
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_db = FAISS.load_local(
        index_path, embedding_model, allow_dangerous_deserialization=True
    )
    return vector_db, embedding_model

def get_similar_chunks(query, vector_db, embedding_model, top_k=5):
    """Retrieve top-k most relevant chunks using vector similarity."""
    if not _FAISS_AVAILABLE or vector_db is None or embedding_model is None:
        return []
    query_embedding = embedding_model.embed_query(query)
    similar_docs = vector_db.similarity_search_by_vector(query_embedding, k=top_k)
    return [doc.page_content for doc in similar_docs]
