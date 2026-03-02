import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.tools import tool

# Load environment variables
load_dotenv()

# Vector DB path
VECTOR_DB_PATH = "hr_faiss_index"

# Initialize embeddings and vector store
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.load_local(
    VECTOR_DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


@tool
def search_hr_policy(query: str) -> str:
    """Search company HR policy documents for specific information.
    
    Use this tool when the question is about company-specific policies like:
    - Company leave policy
    - Company benefits
    - Company work hours
    - Internal processes
    - Company-specific rules and regulations
    
    Args:
        query: The search query to find relevant HR policy documents
        
    Returns:
        Relevant excerpts from company HR policy documents
    """
    try:
        docs = retriever.invoke(query)
        
        if not docs:
            return "No relevant company policy found in the HR documents."
        
        # Format the results
        context = "\n\n".join([
            f"Document {i+1}:\n{doc.page_content}" 
            for i, doc in enumerate(docs)
        ])
        
        return context
    
    except Exception as e:
        return f"Error searching HR policy documents: {str(e)}"

# NEW FUNCTION: Get documents with metadata for source citations
def search_hr_policy_with_sources(query: str):
    """Search HR policy and return documents with metadata for citations.
    
    Args:
        query: The search query
        
    Returns:
        Tuple of (context_string, list_of_documents_with_metadata)
    """
    try:
        # Use similarity_search_with_score for confidence scores
        docs_with_scores = vectorstore.similarity_search_with_score(query, k=4)
        
        if not docs_with_scores:
            return "No relevant company policy found in the HR documents.", []
        
        # Format context
        context = "\n\n".join([
            f"Document {i+1}:\n{doc.page_content}" 
            for i, (doc, score) in enumerate(docs_with_scores)
        ])
        
        # Prepare documents with metadata
        docs_metadata = []
        for doc, score in docs_with_scores:
            docs_metadata.append({
                'content': doc.page_content,
                'metadata': doc.metadata,
                'score': score
            })
        
        return context, docs_metadata
    
    except Exception as e:
        return f"Error searching HR policy documents: {str(e)}", []
        
# Optional: Function to get retriever (if needed elsewhere)
def get_hr_policy_retriever():
    """Returns the HR policy retriever for direct use."""
    return retriever


# Optional: Function to reload vector store (if documents are updated)
def reload_vectorstore(vector_db_path: str = VECTOR_DB_PATH):
    """Reload the vector store from disk.
    
    Args:
        vector_db_path: Path to the FAISS index directory
    """
    global vectorstore, retriever
    
    vectorstore = FAISS.load_local(
        vector_db_path,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    return retriever
