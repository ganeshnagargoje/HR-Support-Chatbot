
import os
from dotenv import load_dotenv
from langfuse import Langfuse
try:
    from langfuse.callback import CallbackHandler
except ImportError:
    # For newer versions of langfuse
    from langfuse.langchain import CallbackHandler

load_dotenv()

# Initialize Langfuse client
langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
)

def get_langfuse_handler(
    session_id: str = None,
    user_id: str = None,
    trace_name: str = "hr-agent-query"
) -> CallbackHandler:
    """Get a Langfuse callback handler for LangChain with user and session tracking.
    
    Args:
        session_id: Optional session identifier for grouping conversations
        user_id: Optional user identifier
        trace_name: Name for the trace (default: "hr-chatbot-query")
        
    Returns:
        CallbackHandler instance for LangChain integration
    """
    # Create handler without parameters - user/session will be set via metadata
    handler = CallbackHandler()
    
    # Store metadata for later use
    handler._metadata = {
        "user_id": user_id,
        "session_id": session_id,
        "trace_name": trace_name
    }
    
    return handler

def create_langfuse_trace(name: str, user_id: str = None, session_id: str = None):
    """Create a new Langfuse trace manually with user and session tracking.
    
    Args:
        name: Name of the trace
        user_id: Optional user identifier
        session_id: Optional session identifier
        
    Returns:
        Langfuse trace object
    """
    # Create trace using the Langfuse client
    try:
        trace = langfuse.trace(
            name=name,
            user_id=user_id,
            session_id=session_id,
            metadata={
                "trace_name": name,
                "user_id": user_id,
                "session_id": session_id
            }
        )
        return trace
    except Exception as e:
        print(f"[DEBUG] Error creating trace: {e}")
        # Return a mock trace for compatibility
        return MockTrace(user_id=user_id, session_id=session_id)

class MockTrace:
    """Mock trace object for fallback compatibility."""
    def __init__(self, user_id=None, session_id=None):
        self.data = {
            "user_id": user_id,
            "session_id": session_id
        }
        self.user_id = user_id
        self.session_id = session_id
    
    def update(self, **kwargs):
        self.data.update(kwargs)
    
    def span(self, **kwargs):
        return MockSpan()
    
    def generation(self, **kwargs):
        return MockGeneration()
    
    def score(self, **kwargs):
        pass

class MockSpan:
    def end(self, **kwargs):
        pass

class MockGeneration:
    def end(self, **kwargs):
        pass
