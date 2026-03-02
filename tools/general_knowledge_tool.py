import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain.tools import tool

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


@tool
def general_hr_knowledge(query: str) -> str:
    """Provide general HR or government policy knowledge.
    
    Use this tool when the question is about general HR concepts like:
    - PPF (Public Provident Fund) details
    - Tax deduction rules
    - Government schemes (EPF, ESI, Gratuity, etc.)
    - General HR best practices
    - Labor laws and regulations
    - Standard HR terminology
    
    This tool uses the LLM's general knowledge, not company-specific documents.
    
    Args:
        query: The question about general HR or government policy
        
    Returns:
        General information about HR practices or government policies
    """
    prompt = f"""Provide accurate general information about the following HR/government policy question:

Question: {query}

Instructions:
1. Provide a clear, factual answer based on general HR practices or government regulations
2. Start with "Based on general HR practices..." or "Based on government regulations..."
3. Include relevant details like percentages, limits, or rules if applicable
4. Clarify that specific company implementation may vary
5. Be professional and concise

Answer:"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content
    
    except Exception as e:
        return f"Error retrieving general HR knowledge: {str(e)}"


# Optional: Function to get custom general knowledge with specific context
def get_general_knowledge_with_context(query: str, context: str) -> str:
    """Get general HR knowledge with additional context.
    
    Args:
        query: The question about general HR or government policy
        context: Additional context to help answer the question
        
    Returns:
        General information about HR practices or government policies
    """
    prompt = f"""Provide accurate general information about the following HR/government policy question:

Context: {context}

Question: {query}

Instructions:
1. Provide a clear, factual answer based on general HR practices or government regulations
2. Consider the provided context when answering
3. Start with "Based on general HR practices..." or "Based on government regulations..."
4. Include relevant details like percentages, limits, or rules if applicable
5. Clarify that specific company implementation may vary
6. Be professional and concise

Answer:"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content
    
    except Exception as e:
        return f"Error retrieving general HR knowledge: {str(e)}"
