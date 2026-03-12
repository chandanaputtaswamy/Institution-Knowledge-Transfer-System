"""
Vector store module for managing embeddings and FAISS database.
Handles creation, updates, and querying of vector embeddings.
"""

import os
import pickle
from typing import List, Tuple
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


class VectorStore:
    """
    Manager class for FAISS vector store and embeddings.
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize the vector store with embedding model.
        
        Args:
            model_name: HuggingFace model for embeddings
        """
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        self.vector_store = None
    
    def create_vector_store(self, documents: List, persist_directory: str = "./chroma_db"):
        """
        Create a FAISS vector store from documents.
        
        Args:
            documents: List of document chunks
            persist_directory: Directory to save the vector store
        
        Returns:
            FAISS vector store
        """
        if not documents:
            raise ValueError("No documents provided to create vector store")
        
        # Create FAISS vector store
        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        
        # Save vector store
        os.makedirs(persist_directory, exist_ok=True)
        self.vector_store.save_local(persist_directory)
        
        return self.vector_store
    
    def add_documents(self, documents: List):
        """
        Add new documents to existing vector store.
        
        Args:
            documents: List of document chunks to add
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Create one first.")
        
        self.vector_store.add_documents(documents)
    
    def search(self, query: str, k: int = 5) -> List[Tuple]:
        """
        Search for relevant documents using similarity search.
        
        Args:
            query: Search query
            k: Number of top results to return
        
        Returns:
            List of relevant documents and their scores
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")
        
        results = self.vector_store.similarity_search_with_score(query, k=k)
        return results
    
    def load_vector_store(self, persist_directory: str = "./chroma_db"):
        """
        Load existing FAISS vector store from disk.
        
        Args:
            persist_directory: Directory containing saved vector store
        """
        if not os.path.exists(persist_directory):
            raise ValueError(f"Vector store directory not found: {persist_directory}")
        
        self.vector_store = FAISS.load_local(
            persist_directory,
            embeddings=self.embeddings
        )
        
        return self.vector_store
    
    def get_vector_store(self):
        """Get the current vector store."""
        return self.vector_store
    
    def clear_vector_store(self):
        """Clear the current vector store."""
        self.vector_store = None
