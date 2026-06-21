from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch
import os

if __name__ == "__main__":
    
    docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")

    faiss_path = os.path.join(store.persist_dir, "faiss.index")

    if not os.path.exists(faiss_path):
        print("[INFO] Building vector store from scratch...")
        store.build_from_documents(docs)
    else:
        print("[INFO] Using existing FAISS index...")

    rag_search = RAGSearch()
    
    query = "What is kafka?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    
    print("Summary:", summary)