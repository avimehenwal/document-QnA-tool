import sys
import chromadb
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain)


# RAG Inputs
PDF_PATHS = [
    "./medical_research_free_papers/fnagi-13-722944.pdf",
    "./medical_research_free_papers/JCI0629178.v1.pdf",
]


def load_pdfs(paths: list[str]):
    """Load one or more PDFs and return a flat list of LangChain Documents."""

    all_docs = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            print(f"File not found, skipping: {path}")
            continue
        loader = PyMuPDFLoader(str(p))
        docs = loader.load()
        print(f"{p.name}: {len(docs)} page(s) loaded")
        all_docs.extend(docs)

    return all_docs


# 1. Load documents to text chunks for LLM
raw_docs = load_pdfs(PDF_PATHS)
print(f"Total pages loaded: {len(raw_docs)}")

# Exit early if no documents were loaded to avoid ZeroDivisionError later.
if not raw_docs:
    print("No documents were loaded. Exiting.")
    sys.exit(0)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = splitter.split_documents(raw_docs)
# Avoid division by zero when computing average chunk size.
if len(chunks) > 0:
    avg_size = sum(len(c.page_content) for c in chunks) // len(chunks)
else:
    avg_size = 0

print(f"Split into {len(chunks)} chunks  "
      f"(avg ~{avg_size} chars each)")


# 2. Embed and store chunks in ChromaDB
persist_dir = "../chroma_db"
client = chromadb.PersistentClient(path=persist_dir)

# default_ef = embedding_functions.DefaultEmbeddingFunction()


def _sanitize_metadata(md: dict) -> dict:
    """Keep only Chroma-supported metadata value types."""
    clean = {}
    for k, v in (md or {}).items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


# Group chunks by document source path (one collection per source document)
chunks_by_source = {}
for c in chunks:
    source = c.metadata.get("source", "unknown_source")
    chunks_by_source.setdefault(source, []).append(c)

collection_names = []

for source, source_chunks in chunks_by_source.items():
    doc_stem = Path(source).stem.lower().replace(" ", "_").replace(".", "_")
    collection_name = f"chunks_{doc_stem}"[:63]  # keep name reasonably short
    collection_names.append(collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        # embedding_function=default_ef
    )

    documents = [d.page_content for d in source_chunks]
    metadatas = [_sanitize_metadata(d.metadata) for d in source_chunks]
    ids = [f"{collection_name}_{i}" for i in range(len(source_chunks))]

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    print(f"Saved {len(source_chunks)} chunks -> collection: {collection_name}")

print(f"\nPersistent DB path: {persist_dir}")
print("Collections created/updated:", collection_names)


# RAG AGENT
system_prompt = (
    "Use the following pieces of context to answer the question. "
    "If you don't know the answer, say you don't know. "
    "Context: {context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])


# Set up retriever from existing vectorstore
vectorstore = Chroma.from_documents(
    documents=chunks,
    persist_directory=persist_dir,
    collection_name="all_chunks"
)
print(f"Vector store created with {vectorstore._collection.count()} documents")


retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

model = ChatOpenAI(
    model="ai/gpt-oss",
    base_url="http://localhost:12434/v1",
    api_key=lambda: "not-needed",
    temperature=0,
    streaming=True,
    # max_tokens=128000,
)

# Build RAG chain
question_answer_chain = create_stuff_documents_chain(model, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)


def ask(query: str, show_sources: bool = True):
    """Run a question through the RAG chain and print a formatted answer."""
    result = rag_chain.invoke({"input": query})

    print("Answer:\n", result["answer"])
    print("\n" + "="*60)
    print("SOURCES & CITATIONS:")
    print("="*60)

    seen = set()
    for i, doc in enumerate(result["context"]):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", None)
        key = (source, page)
        if key not in seen:
            seen.add(key)
            filename = Path(source).name
            print(f"\n[{len(seen)}] File: {filename}")
            # Convert 0-indexed page to 1-indexed when possible.
            if isinstance(page, int):
                page_no = page + 1
            else:
                try:
                    page_no = int(page) + 1
                except Exception:
                    page_no = "?"
            print(f"    Page: {page_no}")
            print(f"    Path: {source}")
            print(f"    Excerpt: {doc.page_content[:200].strip()}...")


print("🔍 Interactive RAG Q&A — type 'quit' to exit\n")
while True:
    question = input("Your question: ").strip()
    if not question:
        exit(0)

    if question.lower() in ("quit", "exit", "q"):
        print("👋 Goodbye!")
        break
    print()
    ask(question)
    print()


# What is the main topic of these documents?
# What are the main causes and treatments of Parkinson's disease?
# What are neuro‑degenerative diseases?
