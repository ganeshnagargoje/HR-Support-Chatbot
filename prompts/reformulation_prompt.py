"""Question reformulation prompt template."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


reformulation_prompt = ChatPromptTemplate.from_messages([
    ("system", """Given a chat history and a follow-up question, rephrase the follow-up question to be a standalone question.

If the question is already standalone, return it as is.
If it's a follow-up, reformulate it to include context from the chat history.

Examples:
- Follow-up: "what is the percentage?" → Standalone: "What is the percentage of PPF deduction every month?"
- Follow-up: "does this apply to my region?" → Standalone: "Does the PPF policy apply to Pune, Maharashtra?"
- Already standalone: "What is the vacation policy?" → "What is the vacation policy?"

Return ONLY the reformulated question."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])
