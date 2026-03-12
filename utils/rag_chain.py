"""
RAG (Retrieval-Augmented Generation) chain module.
Handles the integration of document retrieval with Claude LLM.
"""

import os
from typing import List, Tuple
from anthropic import Anthropic


class RAGChain:
    """
    RAG Chain for question answering using Claude and retrieved documents.
    """
    
    def __init__(self, api_key: str = None, model: str = "claude-3-haiku-20240307"):
        """
        Initialize the RAG chain with Anthropic client.
        
        Args:
            api_key: Anthropic API key (if not provided, uses ANTHROPIC_API_KEY env var)
            model: Claude model to use
        """
        if api_key is None:
            api_key = os.getenv("ANTHROPIC_API_KEY")
        
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
        
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.conversation_history = []
    
    def create_prompt(self, query: str, context: str) -> str:
        """
        Create a prompt for Claude with context and query.
        
        Args:
            query: User question
            context: Retrieved context from documents
        
        Returns:
            Formatted prompt
        """
        prompt = f"""You are an institutional knowledge assistant. Answer the question ONLY using the provided institutional records. 
If the answer is not in the records, say "I don't have that information in the institutional records."

INSTITUTIONAL RECORDS:
{context}

QUESTION: {query}

ANSWER:"""
        return prompt
    
    def answer_question(self, query: str, retrieved_docs: List[Tuple], use_conversation: bool = True) -> str:
        """
        Answer a question using retrieved documents and Claude.
        
        Args:
            query: User question
            retrieved_docs: List of (document, score) tuples from vector search
            use_conversation: Whether to maintain conversation context
        
        Returns:
            Answer from Claude
        """
        # Format retrieved documents as context
        context = self._format_context(retrieved_docs)
        
        # Create prompt
        prompt = self.create_prompt(query, context)
        
        # Add to conversation history
        self.conversation_history.append({
            "role": "user",
            "content": prompt
        })
        
        try:
            # Call Claude API
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=self.conversation_history
            )
            
            # Extract answer
            answer = response.content[0].text
            
            # Add to conversation history
            self.conversation_history.append({
                "role": "assistant",
                "content": answer
            })
            
            return answer
        
        except Exception as e:
            raise Exception(f"Error calling Claude API: {str(e)}")
    
    def _format_context(self, retrieved_docs: List[Tuple]) -> str:
        """
        Format retrieved documents into context string.
        
        Args:
            retrieved_docs: List of (document, score) tuples
        
        Returns:
            Formatted context string
        """
        if not retrieved_docs:
            return "No relevant documents found."
        
        context_parts = []
        for i, (doc, score) in enumerate(retrieved_docs, 1):
            context_parts.append(f"[Document {i}] (Relevance: {score:.2f})\n{doc.page_content}")
        
        return "\n\n".join(context_parts)
    
    def reset_conversation(self):
        """Reset conversation history."""
        self.conversation_history = []
    
    def get_conversation_history(self):
        """Get conversation history."""
        return self.conversation_history
