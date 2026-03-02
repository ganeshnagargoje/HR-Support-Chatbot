import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

import uuid
from pathlib import Path

# -----------------------------------------
# ENV
# -----------------------------------------
load_dotenv()

DATA_FOLDER = "documents"
VECTOR_DB_PATH = "hr_faiss_index"

# -----------------------------------------
# LOAD PDFs
# -----------------------------------------
documents = []

for file in os.listdir(DATA_FOLDER):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(DATA_FOLDER, file))
        documents.extend(loader.load())

print(f"Loaded {len(documents)} pages from PDFs")

# -----------------------------------------
# SPLIT TEXT
# -----------------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} text chunks")

# -----------------------------------------
# Add Rich Metadata During Chunking
# -----------------------------------------
enriched_chunks = []
for chunk in chunks:
    source_path = chunk.metadata.get("source", "")
    page_number = chunk.metadata.get("page", None)
    policy_name = Path(source_path).stem  # file name without extension

    # Optional: auto-detect section heading (basic heuristic)
    first_lines = chunk.page_content.split("\n")[:3]
    section_guess = first_lines[0][:100] if first_lines else "Unknown"

    enriched_metadata = {
        "policy_name": policy_name,
        "source_file": source_path,
        "page_number": page_number,
        "section": section_guess,
        "chunk_id": str(uuid.uuid4())
    }
    chunk.metadata = enriched_metadata
    enriched_chunks.append(chunk)
# -----------------------------------------
# EMBEDDINGS
# -----------------------------------------

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_API_BASE")
)
# -----------------------------------------
# STORE IN VECTOR DB
# -----------------------------------------
vectorstore = FAISS.from_documents(enriched_chunks, embeddings)
vectorstore.save_local(VECTOR_DB_PATH)

print("HR knowledge base successfully indexed")
