import streamlit as st
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

st.set_page_config(
    page_title="Test",
    page_icon="🤖",
    layout="wide"
)

st.title("Test")
st.write("If you see this, Streamlit is working!")

api_key = os.getenv("ANTHROPIC_API_KEY")
if api_key:
    st.success("✓ API Key loaded")
else:
    st.error("✗ API Key not found")
