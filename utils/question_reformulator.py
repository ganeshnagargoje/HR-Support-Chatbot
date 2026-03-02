"""Question reformulation utility."""

from typing import Optional
from langchain_openai import ChatOpenAI
from prompts.templates import reformulation_prompt


def reformulate_question(
    question: str, 
    chat_history: list, 
    llm: ChatOpenAI,
    langfuse_handler: Optional[object] = None
) -> str:
    """Reformulate follow-up questions into standalone questions.
    
    Args:
        question: The user's question
        chat_history: List of previous messages in the conversation
        llm: The language model to use for reformulation
        langfuse_handler: Optional Langfuse callback handler for observability
        
    Returns:
        The reformulated standalone question
    """
    if not chat_history:
        return question
    
    messages = reformulation_prompt.format_messages(
        chat_history=chat_history,
        question=question
    )
    
    # Prepare config for LangChain callbacks
    config = {}
    if langfuse_handler:
        config["callbacks"] = [langfuse_handler]
    
    response = llm.invoke(messages, config=config)
    reformulated = response.content.strip()
    
    # print(f"[DEBUG] Original: {question}")
    # print(f"[DEBUG] Reformulated: {reformulated}\n")
    
    return reformulated
