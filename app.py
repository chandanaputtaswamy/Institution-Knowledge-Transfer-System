"""
Institutional Knowledge Transfer Chatbot - Main Application
A Streamlit-based RAG chatbot that answers questions using institutional documents.
"""

import os
import sys
import streamlit as st
from pathlib import Path
import tempfile

# Load environment variables first
from dotenv import load_dotenv
load_dotenv()

# Add utils to path
sys.path.insert(0, str(Path(__file__).parent))

# Try to import utils
try:
    from utils.loader import process_documents
    from utils.vector_store import VectorStore
    from utils.rag_chain import RAGChain
except ImportError as e:
    st.error(f"Failed to import utils: {e}")
    sys.exit(1)


# Configure Streamlit page
st.set_page_config(
    page_title="Institutional Knowledge Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Title
st.title("🤖 Institutional Knowledge Transfer Chatbot")
st.markdown("Answer questions based on your institutional documents")
st.divider()

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Sidebar
with st.sidebar:
    st.header("Configuration")
    
    # API Key status
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        st.success("✓ API Key Configured")
    else:
        st.error("✗ No API Key - Set ANTHROPIC_API_KEY in .env")
    
    st.divider()
    
    # About
    st.subheader("About This App")
    st.info("""
    This chatbot uses **Retrieval-Augmented Generation (RAG)** to answer questions based only on uploaded institutional documents.
    
    - Uploads documents (PDF or TXT)
    - Splits them into chunks
    - Creates embeddings  
    - Stores in vector database
    - Retrieves relevant context
    - Sends to Claude for answers
    """)


# Main content
st.subheader("📤 Upload Documents")

# File uploader
uploaded_files = st.file_uploader(
    "Select institutional documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

# Process button
if st.button("Process Documents"):
    if not uploaded_files:
        st.warning("Please upload at least one document")
    else:
        with st.spinner("Processing documents..."):
            try:
                all_documents = []
                
                # Process each file
                for uploaded_file in uploaded_files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name
                    
                    # Load and split
                    doc_chunks = process_documents(tmp_path, chunk_size=1000)
                    all_documents.extend(doc_chunks)
                    
                    os.unlink(tmp_path)
                    st.success(f"✓ {uploaded_file.name}")
                
                # Create vector store
                vs = VectorStore()
                vs.create_vector_store(all_documents, persist_directory="./vector_db")
                
                # Initialize RAG chain
                rag = RAGChain(
                    api_key=api_key,
                    model="claude-3-haiku-20240307"
                )
                
                st.session_state.vector_store = vs
                st.session_state.rag_chain = rag
                st.session_state.documents_processed = True
                
                st.success(f"✓ Processed {len(uploaded_files)} file(s) with {len(all_documents)} chunks!")
            
            except Exception as e:
                st.error(f"Error: {str(e)}")


# Chat section
st.subheader("💬 Ask Questions")

if not st.session_state.documents_processed:
    st.info("👆 Upload and process documents first")
else:
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    
    # Chat input
    if user_input := st.chat_input("Ask a question..."):
        # Add to history and display
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        with st.chat_message("user"):
            st.write(user_input)
        
        # Generate response
        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    # Retrieve relevant docs
                    retrieved = st.session_state.vector_store.search(user_input, k=5)
                    
                    # Get answer
                    answer = st.session_state.rag_chain.answer_question(
                        query=user_input,
                        retrieved_docs=retrieved
                    )
                    
                    st.write(answer)
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                    
                    # Show sources
                    with st.expander("Source Documents"):
                        for i, (doc, score) in enumerate(retrieved, 1):
                            st.write(f"**Doc {i}** (Score: {score:.2f})")
                            st.write(doc.page_content[:200] + "...")
            
            except Exception as e:
                st.error(f"Error: {str(e)}")
