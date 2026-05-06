"""Simple RAG ingestion + query example using PDFs.

This script:
- loads all PDFs under medical_research_free_papers/ (hardcoded discovery)
- splits documents into chunks with overlap (simple strategy)
- creates embeddings with SentenceTransformerEmbeddings
- indexes chunks into a FAISS vectorstore and demonstrates a RetrievalQA call

Notes:
- You may need to `pip install langchain sentence-transformers faiss-cpu PyPDF2` or equivalent.
- Adjust the embedding/model classes to fit your runtime environment.
"""

import glob
from pathlib import Path

from langchain.document_loaders import PyPDFLoader
from langchain_community.document_loaders. import CSVLoader

from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain import OpenAI


# knowledge path
PDF_DIR = Path("medical_research_free_papers")
PDF_PATHS = [
    "fnagi-13-722944.pdf",
    "medical_research_free_papers/JCI0629178.v1.pdf"
]

# Directory where Chroma will persist its DB
CHROMA_PERSIST_DIR = "chroma_data"


def load_pdfs(pdf_paths, base_dir: Path = PDF_DIR):
    """Load a list of PDF basenames (or paths). Paths are resolved relative to base_dir.

    Returns a list of langchain Document objects.
    """
    docs = []
    for p in pdf_paths:
        fp = Path(p)
        if not fp.is_absolute():
            fp = base_dir / p
        if not fp.exists():
            print(f"Warning: PDF not found: {fp}")
            continue
        loader = PyPDFLoader(str(fp))
        loaded = loader.load()
        docs.extend(loaded)
    return docs


def chunk_documents(docs, chunk_size=1000, chunk_overlap=200):
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    return chunks


def build_chroma_vectorstore(chunks, persist_directory=CHROMA_PERSIST_DIR):
    # Use SentenceTransformer embeddings and Chroma (chromadb) for persistent storage
    embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(
        documents=chunks, embedding=embedder, persist_directory=persist_directory)
    # ensure persistence to disk
    try:
        vectordb.persist()
    except Exception:
        # older/newer langchain versions may persist differently; ignore if not available
        pass
    return vectordb


def main():
    # Load PDFs from hardcoded list
    raw_docs = load_pdfs(PDF_PATHS, base_dir=PDF_DIR)
    if not raw_docs:
        print(f"No PDFs loaded (check PDF_PATHS and {PDF_DIR}).")
        return

    print(f"Loaded {len(raw_docs)} raw document(s). Chunking...")
    # chunks = chunk_documents(raw_docs, chunk_size=1000, chunk_overlap=200)
    # print(f"Created {len(chunks)} chunks from PDFs.")

    # print("Building Chroma vectorstore with SentenceTransformer embeddings (persistent)...")
    # vectordb = build_chroma_vectorstore(
    #     chunks, persist_directory=CHROMA_PERSIST_DIR)

    # retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    # # LLM: keep local-API style used in your project if available; fall back to langchain.OpenAI
    # try:
    #     from langchain_openai import ChatOpenAI

    #     llm = ChatOpenAI(
    #         model="ai/gpt-oss",
    #         base_url="http://localhost:12434/v1",
    #         api_key=lambda: "not-needed",
    #         temperature=0,
    #     )
    # except Exception:
    #     # Fallback: use LangChain's OpenAI wrapper (requires OPENAI_API_KEY)
    #     llm = OpenAI(temperature=0)

    # qa = RetrievalQA.from_chain_type(
    #     llm=llm, chain_type="stuff", retriever=retriever)

    # # Example query — replace with any question
    # query = "Give a two-sentence neutral summary of the uploaded papers."
    # print("Running example query:", query)
    # resp = qa.run(query)
    # print("\n=== Answer ===\n")
    # print(resp)


if __name__ == "__main__":
    main()
