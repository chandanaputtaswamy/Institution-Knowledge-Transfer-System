"""
Document loader module for processing institutional documents.
Handles loading and processing of PDF and TXT files.
"""

import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(file_path: str) -> List:
    """
    Load documents from various file formats.
    
    Args:
        file_path: Path to the document file (PDF or TXT)
    
    Returns:
        List of loaded documents
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    file_extension = os.path.splitext(file_path)[1].lower()
    
    try:
        if file_extension == ".pdf":
            loader = PyPDFLoader(file_path)
            documents = loader.load()
        elif file_extension == ".txt":
            loader = TextLoader(file_path)
            documents = loader.load()
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        return documents
    
    except Exception as e:
        raise Exception(f"Error loading document: {str(e)}")


def split_documents(documents: List, chunk_size: int = 1000, chunk_overlap: int = 200) -> List:
    """
    Split documents into manageable chunks.
    
    Args:
        documents: List of documents to split
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
    
    Returns:
        List of split document chunks
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    
    split_docs = text_splitter.split_documents(documents)
    return split_docs


def process_documents(file_path: str, chunk_size: int = 1000) -> List:
    """
    Process documents: load and split them.
    
    Args:
        file_path: Path to the document file
        chunk_size: Size of chunks to split into
    
    Returns:
        List of processed document chunks
    """
    documents = load_documents(file_path)
    split_docs = split_documents(documents, chunk_size=chunk_size)
    return split_docs
