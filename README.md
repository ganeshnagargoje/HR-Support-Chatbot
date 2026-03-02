# HR Support Chatbot

An intelligent HR support chatbot built with LangChain, OpenAI, and Streamlit that provides employees with instant answers to HR policy questions using RAG (Retrieval-Augmented Generation) and agentic workflows.

## Features

- **Intelligent Tool Selection**: Automatically routes queries to the appropriate knowledge source (company policies or general HR knowledge)
- **RAG-based Policy Search**: Vector search over company HR documents using FAISS
- **Conversational Memory**: Maintains chat history with context-aware question reformulation
- **Source Citations**: Provides transparent source references with confidence scores
- **Guardrails**: Input/output safety checks and PII detection
- **Caching**: Response caching for improved performance
- **Observability**: Full tracing and monitoring with Langfuse
- **Dual Interface**: CLI and Streamlit web UI

## Architecture

### Core Components

1. **Agent Executor** (`utils/agent_executor.py`)
   - Orchestrates tool selection and execution
   - Manages conversation flow
   - Generates structured responses with citations

2. **Tools** (`tools/`)
   - `hr_policy_tool.py`: Searches company HR documents using vector similarity
   - `general_knowledge_tool.py`: Provides general HR knowledge using LLM

3. **Question Reformulation** (`utils/question_reformulator.py`)
   - Converts follow-up questions into standalone queries
   - Maintains conversational context

4. **Guardrails** (`utils/guardrails.py`)
   - Rule-based and LLM-based content safety checks
   - PII detection and redaction
   - Query validation

5. **Caching** (`utils/cache_manager.py`)
   - Response caching for frequently asked questions
   - Cache hit/miss tracking

6. **Observability** (`utils/langfuse_observability_config.py`)
   - Trace generation and tracking
   - Performance monitoring
   - User session management

## Project Structure

```
.
├── app.py                      # CLI chatbot interface
├── streamlit_app.py            # Web UI interface
├── ingest.py                   # Document ingestion and indexing
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables
│
├── documents/                  # HR policy PDFs
│   ├── 1_ Welcome and Company Overview.pdf
│   ├── 2_ Onboarding Process and New Hire Orientation.pdf
│   └── ...
│
├── hr_faiss_index/            # Vector database
│   ├── index.faiss
│   └── index.pkl
│
├── models/                    # Data schemas
│   └── schemas.py             # Pydantic models for responses
│
├── tools/                     # Agent tools
│   ├── hr_policy_tool.py      # Company policy search
│   └── general_knowledge_tool.py  # General HR knowledge
│
├── utils/                     # Utilities
│   ├── agent_executor.py      # Agent orchestration
│   ├── question_reformulator.py  # Context-aware reformulation
│   ├── guardrails.py          # Safety and validation
│   ├── cache_manager.py       # Response caching
│   └── langfuse_observability_config.py  # Tracing
│
├── prompts/                   # Prompt templates
│   ├── agent_prompt.py
│   ├── reformulation_prompt.py
│   └── templates.py
│
└── cache/                     # Cache storage
```

## Installation

### Prerequisites

- Python 3.8+
- OpenAI API key
- Langfuse account (optional, for observability)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd hr-support-chatbot
```

2. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
Create a `.env` file with:
```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_API_BASE=https://api.openai.com/v1  # Optional

# Langfuse (optional)
LANGFUSE_PUBLIC_KEY=your_public_key
LANGFUSE_SECRET_KEY=your_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

5. Prepare HR documents:
   - Place PDF documents in the `documents/` folder
   - Run the ingestion script:
```bash
python ingest.py
```

## Usage

### CLI Interface

Run the command-line chatbot:
```bash
python app.py
```

Features:
- Interactive chat loop
- Session tracking
- Source citations
- Cache statistics
- User feedback collection

### Web Interface

Launch the Streamlit app:
```bash
streamlit run streamlit_app.py
```

Features:
- Modern web UI
- Real-time chat
- Source document viewer
- Cache statistics dashboard
- Session management
- Configurable settings (guardrails, caching, etc.)

## How It Works

### 1. Document Ingestion

```python
# ingest.py
1. Load PDF documents from documents/ folder
2. Split into chunks (800 chars, 150 overlap)
3. Enrich with metadata (policy name, page, section)
4. Generate embeddings (OpenAI text-embedding-3-small)
5. Store in FAISS vector database
```

### 2. Query Processing

```python
# Query flow
User Question
    ↓
Guardrails Check (safety, PII)
    ↓
Cache Lookup
    ↓ (if miss)
Question Reformulation (with chat history)
    ↓
Agent Tool Selection
    ├─→ search_hr_policy (company docs)
    └─→ general_hr_knowledge (LLM)
    ↓
Response Generation
    ↓
Output Guardrails & Sanitization
    ↓
Cache Storage
    ↓
Structured Response with Citations
```

### 3. Tool Selection Logic

The agent automatically chooses the appropriate tool:

- **search_hr_policy**: For company-specific questions
  - Leave policies
  - Benefits
  - Work hours
  - Internal processes

- **general_hr_knowledge**: For general HR concepts
  - PPF, EPF, ESI
  - Tax deductions
  - Labor laws
  - HR best practices

### 4. Response Structure

```python
{
  "answer_type": "company_policy" | "general_knowledge",
  "confidence": "high" | "medium" | "low",
  "answer": "The actual response text",
  "tool_used": "search_hr_policy" | "general_hr_knowledge",
  "sources": [
    {
      "policy_name": "Leave and Time Off Policies",
      "page": 3,
      "chunk_text": "Relevant excerpt...",
      "confidence_score": 0.92
    }
  ]
}
```

## Key Features Explained

### Guardrails

**Input Guardrails:**
- Blocks system manipulation attempts
- Detects unauthorized data access
- Validates query length and format
- LLM-based content safety checks

**Output Guardrails:**
- PII detection and redaction
- Sensitive information filtering
- Response length validation

### Caching

- Semantic similarity-based caching
- Context-aware cache keys (user_id)
- TTL-based expiration
- Hit/miss rate tracking

### Observability

- Full request tracing with Langfuse
- Tool execution tracking
- Performance metrics
- User feedback collection
- Session-based analytics

### Question Reformulation

Converts follow-up questions into standalone queries:

```
User: "What is the leave policy?"
Bot: "You get 20 days of annual leave..."

User: "How do I apply for it?"
Reformulated: "How do I apply for annual leave?"
```

## Configuration

### Adjusting Retrieval

Edit `tools/hr_policy_tool.py`:
```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}  # Number of chunks to retrieve
)
```

### Chunking Strategy

Edit `ingest.py`:
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,      # Adjust chunk size
    chunk_overlap=150    # Adjust overlap
)
```

### Model Selection

Edit `app.py` or `streamlit_app.py`:
```python
llm = ChatOpenAI(
    model="gpt-4o-mini",  # Change model
    temperature=0         # Adjust creativity
)
```

## Monitoring & Debugging

### View Traces

Access Langfuse dashboard:
```
https://cloud.langfuse.com
```

### Cache Statistics

CLI: Displayed at session end
Web UI: Real-time in sidebar

### Enable Debug Mode

Add to your code:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Extending the System

### Adding New Tools

1. Create tool in `tools/`:
```python
from langchain.tools import tool

@tool
def my_custom_tool(query: str) -> str:
    """Tool description for agent."""
    # Implementation
    return result
```

2. Register in `app.py`:
```python
from tools.my_custom_tool import my_custom_tool
tools = [search_hr_policy, general_hr_knowledge, my_custom_tool]
```

### Adding New Document Types

Modify `ingest.py` to support additional formats:
```python
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader
)
```

## Troubleshooting

### Vector Store Not Found
```bash
python ingest.py  # Rebuild the index
```

### OpenAI API Errors
- Check API key in `.env`
- Verify API quota and billing

### Langfuse Connection Issues
- Verify credentials in `.env`
- Check network connectivity
- Disable observability temporarily

### Poor Retrieval Quality
- Adjust chunk size/overlap in `ingest.py`
- Increase `k` value in retriever
- Improve document quality

## Performance Optimization

1. **Enable Caching**: Reduces API calls for repeated questions
2. **Adjust Chunk Size**: Balance between context and precision
3. **Tune Retrieval K**: More chunks = better context but slower
4. **Use Faster Models**: Switch to gpt-3.5-turbo for speed

## Security Considerations

- API keys stored in `.env` (never commit)
- PII detection and redaction enabled
- Input validation and sanitization
- Rate limiting (implement if needed)
- User authentication (implement if needed)

## Dependencies

Core libraries:
- `langchain`: LLM orchestration framework
- `langchain-openai`: OpenAI integration
- `langchain-community`: Community tools and loaders
- `faiss-cpu`: Vector similarity search
- `streamlit`: Web UI framework
- `langfuse`: Observability and tracing
- `pypdf`: PDF document processing

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Support

For issues or questions:
- Create an issue in the repository
- Contact the development team
- Check Langfuse traces for debugging

## Roadmap

- [ ] Multi-language support
- [ ] Voice interface
- [ ] Advanced analytics dashboard
- [ ] Integration with HR systems
- [ ] Mobile app
- [ ] Fine-tuned embeddings model
