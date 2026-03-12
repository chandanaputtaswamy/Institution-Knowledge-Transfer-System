import sys
import os
from pathlib import Path

print("Starting debug...")

# Add utils to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    print("1. Loading environment...")
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    print(f"   API Key set: {api_key is not None}")
    
    print("2. Importing streamlit...")
    import streamlit as st
    print("   ✓ Streamlit imported")
    
    print("3. Importing utils...")
    from utils.loader import process_documents
    from utils.vector_store import VectorStore
    from utils.rag_chain import RAGChain
    print("   ✓ Utils imported")
    
    print("4. Initializing session state...")
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    print("   ✓ Session state OK")
    
    print("\n✓ All imports successful!")
    print("The app should work. Try starting streamlit again.")
    
except Exception as e:
    print(f"\n✗ Error: {str(e)}")
    import traceback
    traceback.print_exc()
