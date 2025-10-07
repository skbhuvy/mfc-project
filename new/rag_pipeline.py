# rag_pipeline.py
import os
import json
from pathlib import Path
from typing import List
try:
    import faiss
    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False
import numpy as np

from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.llms import LlamaCpp
from langchain.prompts import PromptTemplate
import sys
# make sure project root (parent of this 'new' folder) is on sys.path so imports work
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from new.flashcard_maker import make_flashcards

# ------ CONFIG ------
# Determine RAW_DIR by checking several likely locations so the script works
# whether run from project root or from the new/ folder.
POSSIBLE_RAW_DIRS = [
    PROJECT_ROOT / 'data' / 'raw' / 'dsa',
    PROJECT_ROOT / 'data' / 'raw',
    PROJECT_ROOT / 'new' / 'data' / 'raw',
    PROJECT_ROOT / 'new' / 'data',
    HERE / 'data' / 'raw',
    HERE / 'data',
]

RAW_DIR = None
for p in POSSIBLE_RAW_DIRS:
    if p.exists():
        RAW_DIR = p
        break
if RAW_DIR is None:
    RAW_DIR = PROJECT_ROOT / 'data' / 'raw'
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
TOP_K = 8
VECTOR_INDEX_PATH = "faiss_index.bin"
DOCS_META_PATH = "docs_meta.json"

# Maximum number of characters to send as context to the LLM. This keeps the
# prompt+context small enough to fit within common model context windows
# (e.g. 4k tokens). It's a simple heuristic — you can reduce/increase it
# depending on your model and needs.
MAX_CONTEXT_CHARS = 3000

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLAMA_GGUF_PATH = r"C:\Users\sures\Downloads\llama-2-7b-chat.Q5_K_M.gguf"  # <- set this

# ------ 1. Embedding model ------
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

def embed_texts(texts: List[str]) -> np.ndarray:
    return embed_model.encode(texts, show_progress_bar=True, convert_to_numpy=True).astype("float32")


# Simple in-memory index fallback when FAISS is not installed
class SimpleIndex:
    def __init__(self, vectors: np.ndarray):
        # vectors: (N, D), assumed float32
        self.vectors = vectors.astype('float32')
        # normalize for cosine / inner product similarity
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.normed = self.vectors / norms

    def add(self, vectors: np.ndarray):
        # append vectors
        v = vectors.astype('float32')
        self.vectors = np.vstack([self.vectors, v])
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.normed = self.vectors / norms

    def search(self, qvec: np.ndarray, k: int):
        # qvec: (1, D)
        q = qvec.astype('float32')
        qnorm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        # cosine similarity via dot on normalized vectors
        sims = (self.normed @ qnorm.T).squeeze(1)  # (N,)
        # get top k indices
        if sims.size == 0:
            return np.array([[]], dtype=np.int64), np.array([[]], dtype=np.float32)
        idx = np.argsort(-sims)[:k]
        return sims[idx], idx

# ------ 2. Load and chunk all .txt files ------
def load_and_chunk_txt_files() -> List[Document]:
    docs = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    for txt_file in RAW_DIR.glob("*.txt"):
        with open(txt_file, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            meta = {"source": str(txt_file), "chunk_id": f"{txt_file.stem}_c{i}"}
            docs.append(Document(page_content=chunk, metadata=meta))
    return docs

# ------ 3. Build FAISS index ------
def build_faiss_index(docs: List[Document]):
    if not docs:
        print("[WARN] No documents found to index. Please add .txt files under data/raw/ or data/raw/dsa.")
        return None, [], []
    texts = [d.page_content for d in docs]
    metas = [d.metadata for d in docs]
    vectors = embed_texts(texts)
    d = vectors.shape[1]
    if HAS_FAISS:
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(d)  # inner product similarity
        index.add(vectors)
        faiss.write_index(index, VECTOR_INDEX_PATH)
    else:
        index = SimpleIndex(vectors)
        # save vectors for later
        np.save(VECTOR_INDEX_PATH + '.npy', vectors)
    with open(DOCS_META_PATH, "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False, indent=2)
    print(f"[INFO] FAISS index and metadata saved.")
    return index, metas, texts

# ------ 4. Load FAISS index ------
def load_faiss_index():
    if HAS_FAISS:
        index = faiss.read_index(VECTOR_INDEX_PATH)
    else:
        vectors = np.load(VECTOR_INDEX_PATH + '.npy')
        index = SimpleIndex(vectors)
    with open(DOCS_META_PATH, "r", encoding="utf-8") as f:
        metas = json.load(f)
    return index, metas

# ------ 5. Simple retriever ------
class FaissRetriever:
    def __init__(self, index, metas, embedder, top_k=TOP_K):
        self.index = index
        self.metas = metas
        self.embedder = embedder
        self.top_k = top_k

    def retrieve(self, query: str):
        qvec = self.embedder.encode([query], convert_to_numpy=True).astype("float32")
        if HAS_FAISS:
            faiss.normalize_L2(qvec)
            D, I = self.index.search(qvec, self.top_k)
            results = [self.metas[i] for i in I[0] if 0 <= i < len(self.metas)]
            return results, I[0], D[0]
        else:
            sims, idx = self.index.search(qvec, self.top_k)
            # sims, idx are 1-D arrays
            results = [self.metas[int(i)] for i in idx if 0 <= int(i) < len(self.metas)]
            return results, idx, sims

# ------ 6. Load LLM ------
def get_llm():
    if not os.path.exists(LLAMA_GGUF_PATH):
        raise FileNotFoundError(f"GGUF model not found at {LLAMA_GGUF_PATH}")
    return LlamaCpp(model_path=LLAMA_GGUF_PATH, n_ctx=4096, n_threads=6, verbose=False)

# ------ 7. Prompts ------
QA_PROMPT = """
You are an assistant that **only answers** from the provided context. 
If the answer cannot be found in the context, respond exactly: "I do not have enough information to answer this question."

Context:
{context}

Question:
{question}

Answer concisely and cite sources when appropriate.
"""

qa_prompt_template = PromptTemplate(template=QA_PROMPT, input_variables=["context", "question"])

# ------ 8. Answer question ------
def answer_question(query: str, index, metas, docs_texts):
    retriever = FaissRetriever(index, metas, embed_model)
    results, idxs, dists = retriever.retrieve(query)
    # Build a context from the retrieved passages but cap the total size
    selected_passages = [docs_texts[i] for i in idxs if i < len(docs_texts)]
    context_parts = []
    total = 0
    for p in selected_passages:
        if total + len(p) > MAX_CONTEXT_CHARS:
            # if adding the full passage would exceed the budget, add a truncated
            # tail of the passage to preserve the most relevant ending.
            remaining = MAX_CONTEXT_CHARS - total
            if remaining > 0:
                context_parts.append(p[-remaining:])
                total += remaining
            break
        context_parts.append(p)
        total += len(p)

    context = "\n\n---\n\n".join(context_parts)
    if not context.strip():
        return "I do not have enough information to answer this question."

    llm = get_llm()
    chain = qa_prompt_template | llm
    try:
        return chain.invoke({"context": context, "question": query}).strip()
    except ValueError as e:
        # Catch common llama_cpp error when requested tokens exceed context window
        msg = str(e)
        if "exceed context window" in msg or "Requested tokens" in msg:
            return (
                "The context plus the requested generation length exceed the model's"
                " context window. Try reducing CHUNK_SIZE/CHUNK_OVERLAP, lowering"
                " TOP_K, or using a model with a larger context window."
            )
        raise

# ------ 9. Flashcard generation ------
def generate_flashcards(topic: str, index, metas, docs_texts, top_k=4):
    retriever = FaissRetriever(index, metas, embed_model, top_k=top_k)
    results, idxs, dists = retriever.retrieve(topic)
    passages = [docs_texts[i] for i in idxs if i < len(docs_texts)]
    # Cap the size of the passage we hand to the flashcard generator as well
    context_parts = []
    total = 0
    for p in passages:
        if total + len(p) > MAX_CONTEXT_CHARS:
            remaining = MAX_CONTEXT_CHARS - total
            if remaining > 0:
                context_parts.append(p[-remaining:])
                total += remaining
            break
        context_parts.append(p)
        total += len(p)

    passage = "\n\n".join(context_parts)
    if not passage.strip():
        return []

    # call the flashcard maker with a bounded context
    make_flashcards(passage, "anki_cards.csv")
    return []

# ------ 10. Full pipeline example ------
if __name__ == "__main__":
    print("[INFO] Loading and chunking .txt files from data/raw/dsa ...")
    docs = load_and_chunk_txt_files()
    index, metas, docs_texts = build_faiss_index(docs)
    if index is None:
        print("[ERROR] No documents were found or index could not be built. Exiting pipeline.")
        print("Checked the following paths for raw text files:")
        for p in POSSIBLE_RAW_DIRS:
            print('  -', p)
        raise SystemExit(1)

    # Example: answer a DSA question
    query = "What is the time complexity of inserting a node in a singly linked list?"
    answer = answer_question(query, index, metas, [d.page_content for d in docs])
    print("\n[QA ANSWER]:\n", answer)

    # Example: generate flashcards
    topic = "Binary Search Tree"
    generate_flashcards(topic, index, metas, [d.page_content for d in docs])
