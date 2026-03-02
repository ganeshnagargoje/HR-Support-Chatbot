"""Streamlit UI for HR Support Chatbot."""

import streamlit as st
import uuid
from datetime import datetime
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
from utils.langfuse_observability_config import get_langfuse_handler, create_langfuse_trace, langfuse
from utils.guardrails import check_query_safety, check_response_safety, sanitize_response
from utils.cache_manager import get_cached_response, cache_response, get_cache_stats

# Load environment
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="HR Support Chatbot",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #1f77b4;
    }
    .bot-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
    .cached-badge {
        background-color: #ffd700;
        color: #000;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .blocked-badge {
        background-color: #ff4444;
        color: #fff;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .source-box {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 0.3rem;
        padding: 0.5rem;
        margin-top: 0.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.chat_history = []
    st.session_state.messages = []
    st.session_state.user_id = None
    st.session_state.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    st.session_state.tools = [search_hr_policy, general_hr_knowledge]
    st.session_state.llm_with_tools = st.session_state.llm.bind_tools(st.session_state.tools)

# Sidebar
with st.sidebar:
    st.markdown("### 👤 User Information")
    
    # User ID input
    if st.session_state.user_id is None:
        user_id_input = st.text_input(
            "Employee ID",
            placeholder="Enter your employee ID",
            help="Optional: Enter your employee ID for personalized tracking"
        )
        if st.button("Start Session"):
            st.session_state.user_id = user_id_input if user_id_input else "anonymous"
            st.rerun()
    else:
        st.success(f"Logged in as: **{st.session_state.user_id}**")
        if st.button("Change User"):
            st.session_state.user_id = None
            st.rerun()
    
    st.markdown("---")
    
    # Session info
    st.markdown("### 📊 Session Info")
    st.info(f"**Session ID:** {st.session_state.session_id[:8]}...")
    st.info(f"**Messages:** {len(st.session_state.messages)}")
    
    st.markdown("---")
    
    # Cache statistics
    st.markdown("### ⚡ Cache Statistics")
    cache_stats = get_cache_stats()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Hit Rate", f"{cache_stats['hit_rate_percent']}%")
        st.metric("Hits", cache_stats['hits'])
    with col2:
        st.metric("Cache Size", cache_stats['cache_size'])
        st.metric("Misses", cache_stats['misses'])
    
    st.markdown("---")
    
    # Settings
    st.markdown("### ⚙️ Settings")
    show_sources = st.checkbox("Show Sources", value=True)
    show_metadata = st.checkbox("Show Metadata", value=True)
    enable_guardrails = st.checkbox("Enable Guardrails", value=True)
    enable_cache = st.checkbox("Enable Cache", value=True)
    
    st.markdown("---")
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.messages = []
        st.rerun()
    
    # View on Langfuse
    st.markdown("---")
    st.markdown("### 📈 Observability")
    st.link_button(
        "View on Langfuse",
        "https://cloud.langfuse.com",
        use_container_width=True
    )

# Main content
st.markdown('<div class="main-header">💼 HR Support Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask me anything about HR policies, benefits, and workplace guidelines</div>', unsafe_allow_html=True)

# Check if user is logged in
if st.session_state.user_id is None:
    st.warning("👈 Please enter your Employee ID in the sidebar to start chatting")
    st.stop()

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display metadata if enabled
        if show_metadata and "metadata" in message:
            metadata = message["metadata"]
            cols = st.columns(4)
            with cols[0]:
                st.caption(f"Type: {metadata.get('answer_type', 'N/A')}")
            with cols[1]:
                st.caption(f"Confidence: {metadata.get('confidence', 'N/A')}")
            with cols[2]:
                st.caption(f"Tool: {metadata.get('tool_used', 'N/A')}")
            with cols[3]:
                if metadata.get('cached'):
                    st.markdown('<span class="cached-badge">⚡ CACHED</span>', unsafe_allow_html=True)
        
        # Display sources if available
        if show_sources and "sources" in message and message["sources"]:
            with st.expander("📚 View Sources"):
                for i, source in enumerate(message["sources"], 1):
                    # Use a container for better formatting
                    with st.container():
                        st.markdown(f"#### 📄 Source {i}")
                        st.markdown(f"**Policy:** {source['policy_name']}")
                        if source.get('page'):
                            st.markdown(f"**Page:** {source.get('page', 'N/A')}")
                        
                        # Confidence score with color
                        confidence_pct = source['confidence_score'] * 100
                        st.markdown(f"**Confidence Score:** :green[{confidence_pct:.1f}%]")
                        
                        st.markdown("---")
                        st.markdown("**Relevant Text:**")
                        
                        # Display text in a text area for proper formatting
                        st.text_area(
                            label="",
                            value=source['chunk_text'],
                            height=150,
                            disabled=True,
                            key=f"source_{i}_{hash(source['chunk_text'][:50])}"
                        )
                        st.markdown("")  # Add spacing

# Chat input
if prompt := st.chat_input("Ask me about HR policies, benefits, leave, etc."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Add to messages
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Check guardrails if enabled
    if enable_guardrails:
        is_safe, violation_msg = check_query_safety(prompt, st.session_state.user_id)
        if not is_safe:
            with st.chat_message("assistant"):
                st.error(f"🚫 Query Blocked: {violation_msg}")
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"🚫 Query Blocked: {violation_msg}",
                "metadata": {"blocked": True}
            })
            st.stop()
    
    # Check cache if enabled
    cached_response = None
    if enable_cache:
        cache_context = {"user_id": st.session_state.user_id}
        cached_response = get_cached_response(prompt, cache_context)
    
    # Process query
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                if cached_response:
                    # Use cached response
                    response = HRResponse(**cached_response)
                    is_cached = True
                else:
                    # Create trace
                    trace = create_langfuse_trace(
                        name="hr-chatbot-query",
                        user_id=st.session_state.user_id,
                        session_id=st.session_state.session_id
                    )
                    trace.update(input=prompt)
                    
                    # Get handler
                    langfuse_handler = get_langfuse_handler(
                        session_id=st.session_state.session_id,
                        user_id=st.session_state.user_id,
                        trace_name="hr-chatbot-query"
                    )
                    
                    # Reformulate question
                    reformulation_span = trace.span(
                        name="question-reformulation",
                        input={"original_question": prompt, "chat_history_length": len(st.session_state.chat_history)},
                        metadata={"user_id": st.session_state.user_id, "session_id": st.session_state.session_id}
                    )
                    
                    standalone_question = reformulate_question(
                        prompt,
                        st.session_state.chat_history,
                        st.session_state.llm,
                        langfuse_handler=langfuse_handler
                    )
                    
                    reformulation_span.end(output=standalone_question)
                    
                    # Execute agent
                    response = execute_agent(
                        standalone_question,
                        st.session_state.chat_history,
                        st.session_state.llm_with_tools,
                        st.session_state.llm,
                        langfuse_handler=langfuse_handler,
                        trace=trace,
                        user_id=st.session_state.user_id,
                        session_id=st.session_state.session_id
                    )
                    
                    # Check output guardrails
                    if enable_guardrails:
                        is_safe_output, output_violation = check_response_safety(response.answer)
                        if not is_safe_output:
                            st.error(f"🚫 Response blocked: {output_violation}")
                            trace.update(
                                output="Response blocked by guardrails",
                                metadata={"blocked": True, "reason": output_violation}
                            )
                            st.stop()
                    
                    # Sanitize output
                    response.answer = sanitize_response(response.answer)
                    
                    # Cache response
                    if enable_cache:
                        cache_response(
                            query=prompt,
                            response=response.model_dump(),
                            context={"user_id": st.session_state.user_id},
                            metadata={
                                "answer_type": response.answer_type,
                                "confidence": response.confidence,
                                "tool_used": response.tool_used
                            }
                        )
                    
                    # Update trace
                    trace.update(
                        output=response.answer,
                        metadata={
                            "answer_type": response.answer_type,
                            "confidence": response.confidence,
                            "tool_used": response.tool_used,
                            "num_sources": len(response.sources),
                            "user_id": st.session_state.user_id,
                            "session_id": st.session_state.session_id
                        }
                    )
                    
                    is_cached = False
                
                # Display response
                st.markdown(response.answer)
                
                # Display metadata
                if show_metadata:
                    cols = st.columns(4)
                    with cols[0]:
                        st.caption(f"Type: {response.answer_type}")
                    with cols[1]:
                        st.caption(f"Confidence: {response.confidence}")
                    with cols[2]:
                        st.caption(f"Tool: {response.tool_used}")
                    with cols[3]:
                        if is_cached:
                            st.markdown('<span class="cached-badge">⚡ CACHED</span>', unsafe_allow_html=True)
                
                # Display sources
                if show_sources and response.sources:
                    with st.expander("📚 View Sources"):
                        for i, source in enumerate(response.sources, 1):
                            # Use a container for better formatting
                            with st.container():
                                st.markdown(f"#### 📄 Source {i}")
                                st.markdown(f"**Policy:** {source.policy_name}")
                                if source.page:
                                    st.markdown(f"**Page:** {source.page}")
                                
                                # Confidence score with color
                                confidence_pct = source.confidence_score * 100
                                st.markdown(f"**Confidence Score:** :green[{confidence_pct:.1f}%]")
                                
                                st.markdown("---")
                                st.markdown("**Relevant Text:**")
                                
                                # Display text in a text area for proper formatting
                                st.text_area(
                                    label="",
                                    value=source.chunk_text,
                                    height=150,
                                    disabled=True,
                                    key=f"source_new_{i}_{hash(source.chunk_text[:50])}"
                                )
                                st.markdown("")  # Add spacing
                
                # Update chat history
                st.session_state.chat_history.append(HumanMessage(content=prompt))
                st.session_state.chat_history.append(AIMessage(content=response.answer))
                
                # Add to messages
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response.answer,
                    "metadata": {
                        "answer_type": response.answer_type,
                        "confidence": response.confidence,
                        "tool_used": response.tool_used,
                        "cached": is_cached
                    },
                    "sources": [
                        {
                            "policy_name": s.policy_name,
                            "page": s.page,
                            "confidence_score": s.confidence_score,
                            "chunk_text": s.chunk_text
                        }
                        for s in response.sources
                    ] if response.sources else []
                })
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"❌ Error: {str(e)}",
                    "metadata": {"error": True}
                })

# Footer
st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #666; font-size: 0.9rem;">'
    'HR Support Chatbot with Observability, Guardrails & Caching | '
    f'Session: {st.session_state.session_id[:8]}...'
    '</div>',
    unsafe_allow_html=True
)
