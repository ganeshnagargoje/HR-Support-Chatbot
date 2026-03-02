import os
import uuid
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

# Import tools
from tools.hr_policy_tool import search_hr_policy
from tools.general_knowledge_tool import general_hr_knowledge

# Import models
from models.schemas import HRResponse

# Import utils
from utils.question_reformulator import reformulate_question
from utils.agent_executor import execute_agent
from utils.langfuse_observability_config  import get_langfuse_handler, create_langfuse_trace, langfuse

# Add this import at the top
from utils.guardrails import check_query_safety, check_response_safety, sanitize_response

# Import cache
from utils.cache_manager import get_cached_response, cache_response, print_cache_stats


# -----------------------------------------
# ENV
# -----------------------------------------
load_dotenv()

# -----------------------------------------
# LLM
# -----------------------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# -----------------------------------------
# COLLECT TOOLS
# -----------------------------------------
tools = [search_hr_policy, general_hr_knowledge]

# -----------------------------------------
# BIND TOOLS TO LLM
# -----------------------------------------
llm_with_tools = llm.bind_tools(tools)

# -----------------------------------------
# CHAT LOOP WITH TOOLS
# -----------------------------------------
def chat():
    print("\nHR Support Chatbot with Tools (type 'exit' to quit)\n")
    
    # Generate session ID for this conversation
    session_id = str(uuid.uuid4())
    user_id = input("Enter your employee ID (or press Enter to skip): ").strip() or "anonymous"

    print(f"\n📊 Session ID: {session_id}")
    print(f"👤 User ID: {user_id}\n")

    chat_history = []

    while True:
        question = input("Employee: ")
        if question.lower() == "exit":
            break

        # GUARDRAIL: Check input safety
        is_safe, violation_msg = check_query_safety(question, user_id)
        if not is_safe:
            print(f"\n🚫 Query Blocked: {violation_msg}")
            print("-" * 60)
            continue

        # Create a new trace for this query
        trace = create_langfuse_trace(
            name="hr-chatbot-query",
            user_id=user_id,
            session_id=session_id
            )
        
        # Add input to trace
        trace.update(input=question)
        
        # Get Langfuse callback handler
        langfuse_handler = get_langfuse_handler(
            session_id=session_id,
            user_id=user_id,
            trace_name="hr-chatbot-query"
            )
        
        try:
            # CACHE: Check if response is cached
            cache_context = {"user_id": user_id}
            cached_response = get_cached_response(question, cache_context)
            
            if cached_response:
                # Use cached response
                response = HRResponse(**cached_response)
                
                # Update chat history
                chat_history.append(HumanMessage(content=question))
                chat_history.append(AIMessage(content=response.answer))
                
                # Display cached response
                print(f"\n[Type: {response.answer_type}] [CACHED ⚡]")
                print(f"[Confidence: {response.confidence}]")
                print(f"[Tool Used: {response.tool_used}]")
                print(f"\nHR Bot: {response.answer}")
                
                # Display sources if available
                if response.sources:
                    print("\n" + "="*60)
                    print("📚 SOURCES:")
                    print("="*60)
                    for i, source in enumerate(response.sources, 1):
                        print(f"\n📄 Source {i}:")
                        print(f"   Policy: {source.policy_name}")
                        if source.page:
                            print(f"   Page: {source.page}")
                        print(f"   Confidence: {source.confidence_score:.3f}")
                
                # Update trace for cached response
                trace.update(
                    output=response.answer,
                    metadata={
                        "cached": True,
                        "answer_type": response.answer_type,
                        "confidence": response.confidence,
                        "tool_used": response.tool_used,
                        "user_id": user_id,
                        "session_id": session_id
                    }
                )
                
                print("-" * 60)
                continue
            
            # Step 1: Reformulate question using chat history
            reformulation_span = trace.span(
                    name="question-reformulation",
                    input={"original_question": question, "chat_history_length": len(chat_history)},
                    metadata={"user_id": user_id, "session_id": session_id}
                    )

            standalone_question = reformulate_question(
                    question, 
                    chat_history, 
                    llm,
                    langfuse_handler=langfuse_handler
                    )
            
            reformulation_span.end(output=standalone_question)
    
            # Step 2: Execute agent with tools
            response = execute_agent(
                    standalone_question, 
                    chat_history, 
                    llm_with_tools, 
                    llm,
                    langfuse_handler=langfuse_handler,
                    trace=trace,
                    user_id=user_id,
                    session_id=session_id
                    )

            # GUARDRAIL: Check output safety
            is_safe_output, output_violation = check_response_safety(response.answer)
            if not is_safe_output:
                print(f"\n🚫 Response blocked due to safety concerns: {output_violation}")
                trace.update(
                    output="Response blocked by guardrails",
                    metadata={
                        "blocked": True,
                        "reason": output_violation,
                        "user_id": user_id,
                        "session_id": session_id
                    }
                )
                print("-" * 60)
                continue

            # GUARDRAIL: Sanitize output (redact PII)
            sanitized_answer = sanitize_response(response.answer)
            response.answer = sanitized_answer
            
            # CACHE: Store response in cache
            cache_response(
                query=question,
                response=response.model_dump(),
                context={"user_id": user_id},
                metadata={
                    "answer_type": response.answer_type,
                    "confidence": response.confidence,
                    "tool_used": response.tool_used
                }
            )

            # Step 3: Update chat history
            chat_history.append(HumanMessage(content=question))
            chat_history.append(AIMessage(content=response.answer))

            # Step 4: Display structured output
            print(f"\n[Type: {response.answer_type}]")
            print(f"[Confidence: {response.confidence}]")
            print(f"[Tool Used: {response.tool_used}]")
            print(f"\nHR Bot: {response.answer}")

            # Step 5: Display source citations if available
            if response.sources:
                print("\n" + "="*60)
                print("📚 SOURCES:")
                print("="*60)
                for i, source in enumerate(response.sources, 1):
                    print(f"\n📄 Source {i}:")
                    print(f"   Policy: {source.policy_name}")
                    if source.page:
                        print(f"   Page: {source.page}")
                    print(f"   Confidence: {source.confidence_score:.3f}")
                    print(f"   Text Preview:")
                    # Better text formatting with word wrap
                    import textwrap
                    wrapped_text = textwrap.fill(source.chunk_text, width=70, initial_indent='      ', subsequent_indent='      ')
                    print(wrapped_text)

            # Update trace with output and metadata
            trace.update(
                    output=response.answer,
                    metadata={
                        "answer_type": response.answer_type,
                        "confidence": response.confidence,
                        "tool_used": response.tool_used,
                        "num_sources": len(response.sources),
                        "user_id": user_id,
                        "session_id": session_id,
                        "conversation_turn": len(chat_history) // 2
                        }
                    )
            
            # Optional: Collect user feedback
            feedback = input("\n👍/👎 Was this answer helpful? (y/n/skip): ").strip().lower()
            if feedback in ['y', 'n']:
                trace.score(
                        name="user-feedback",
                        value=1 if feedback == 'y' else 0,
                        comment="User feedback on answer quality"
                    )
        except Exception as e:
                print(f"\n❌ Error: {str(e)}")
                trace.update(
                    output=f"Error: {str(e)}",
                    metadata={"error": True}
                )
        print("-" * 60)

    # Flush any pending traces
    langfuse.flush()
    
    # Print cache statistics
    print_cache_stats()
    
    print(f"\n✅ Session ended. View traces at: https://cloud.langfuse.com")


if __name__ == "__main__":
    chat()
