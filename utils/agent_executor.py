"""Agent execution utility."""

from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from prompts.templates import agent_prompt
from models.schemas import HRResponse, SourceCitation
from tools.hr_policy_tool import search_hr_policy, search_hr_policy_with_sources
from tools.general_knowledge_tool import general_hr_knowledge


def execute_agent(
    question: str, 
    chat_history: list, 
    llm_with_tools: ChatOpenAI, 
    llm: ChatOpenAI,
    langfuse_handler: Optional[object] = None,
    trace = None,
    user_id: str = None,
    session_id: str = None
) -> HRResponse:
    """Execute agent with tool calling.
    
    Args:
        question: The user's question
        chat_history: List of previous messages in the conversation
        llm_with_tools: The language model with tools bound
        llm: The base language model for generating final answers
        langfuse_handler: Optional Langfuse callback handler
        trace: Optional Langfuse trace object
        user_id: Optional user identifier
        session_id: Optional session identifier
        
    Returns:
        HRResponse object with answer, type, confidence, and tool used
    """
    messages = agent_prompt.format_messages(
        chat_history=chat_history,
        question=question
    )

    # Prepare config for LangChain callbacks with metadata
    config = {
        "metadata": {
            "user_id": user_id,
            "session_id": session_id
        }
    }
    if langfuse_handler:
        config["callbacks"] = [langfuse_handler]
    
     # Agent decides which tool to use
    if trace:
        generation = trace.generation(
            name="agent-tool-selection",
            model="gpt-4o-mini",
            input=messages
        )

    # Step 1: Agent decides which tool to use
    response = llm_with_tools.invoke(messages, config=config)

    if trace and generation:
        generation.end(output=response.content)
    
    # Step 2: Execute tool if requested
    if response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        
        # print(f"[DEBUG] Tool Called: {tool_name}")
        # print(f"[DEBUG] Tool Args: {tool_args}\n")
        
        # Initialize sources list
        sources = []

        # Track tool execution as a span
        if trace:
            tool_span = trace.span(
                name=f"tool-execution-{tool_name}",
                input=tool_args
            )

        # Execute the tool
        if tool_name == "search_hr_policy":
            query = tool_args.get('query', '')            
            # Track retrieval as a separate span
            if trace:
                retrieval_span = trace.span(
                    name="vector-retrieval",
                    input={"query": query, "top_k": 4},
                    metadata={"retriever_type": "FAISS"}
                )
            tool_result, docs_metadata = search_hr_policy_with_sources(tool_args.get('query', ''))
            answer_type = "company_policy"

            # Track retrieval metrics
            if trace and retrieval_span:
                    retrieval_span.end(
                        output={
                            "num_chunks": len(docs_metadata),
                            "avg_chunk_size": sum(len(d['content']) for d in docs_metadata) / len(docs_metadata) if docs_metadata else 0
                        },
                        metadata={
                            "top_k": 4,
                            "chunks_retrieved": len(docs_metadata),
                            "avg_relevance_score": sum(1.0 / (1.0 + d['score']) for d in docs_metadata) / len(docs_metadata) if docs_metadata else 0
                        }
                    )
                
            # Build source citations from enriched_chunks metadata
            for doc_meta in docs_metadata:
                metadata = doc_meta['metadata']
                # Extract metadata fields (adjust based on your enriched_chunks structure)
                source = SourceCitation(
                    policy_name=metadata.get('policy_name', 'Unknown Policy'),
                    page=metadata.get('page_number', None),
                    chunk_text=doc_meta['content'][:300] + "..." if len(doc_meta['content']) > 300 else doc_meta['content'],
                    confidence_score=round(1.0 / (1.0 + doc_meta['score']), 3)  # Convert distance to similarity score
                )
                sources.append(source)

        elif tool_name == "general_hr_knowledge":
            tool_result = general_hr_knowledge.invoke(tool_args)
            answer_type = "general_knowledge"
        else:
            tool_result = "Unknown tool"
            answer_type = "general_knowledge"
        
        # Step 3: Generate final answer using tool result
        final_prompt = f"""Based on the tool result, provide a clear answer to the employee's question.

Question: {question}

Tool Result:
{tool_result}

Provide a professional, concise answer."""

        if trace:
            final_generation = trace.generation(
                name="final-answer-generation",
                model="gpt-4o-mini",
                input=final_prompt
            )

        final_response = llm.invoke([HumanMessage(content=final_prompt)], config=config)

        if trace and final_generation:
            final_generation.end(output=final_response.content)

        return HRResponse(
            answer_type=answer_type,
            confidence="high" if tool_result and "No relevant" not in tool_result else "low",
            answer=final_response.content,
            tool_used=tool_name,
            sources=sources  # ADD THIS
        )
    else:
        # No tool called, direct answer
        if trace:
            direct_generation = trace.generation(
                name="direct-answer",
                model="gpt-4o-mini",
                input=str(messages)
            )
            direct_generation.end(output=response.content)

        return HRResponse(
            answer_type="general_knowledge",
            confidence="medium",
            answer=response.content,
            tool_used="none",
            sources=[]  # ADD THIS
        )
