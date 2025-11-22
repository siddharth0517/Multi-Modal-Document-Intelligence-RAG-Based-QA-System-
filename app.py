import streamlit as st
import os
from vector_store import VectorStore
from llm_qa import LLMQA
import config

st.set_page_config(page_title="Multi-Modal RAG | Nvidia Powered", layout="wide")

if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'qa_system' not in st.session_state:
    st.session_state.qa_system = None
if 'loaded' not in st.session_state:
    st.session_state.loaded = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

def load_resources():
    faiss_file = os.path.join(config.VECTOR_STORE_PATH, "index.faiss")
    if os.path.exists(faiss_file) or os.path.exists(f"{config.VECTOR_STORE_PATH}.faiss"):
        try:
            vector_store = VectorStore(model_name=config.EMBEDDING_MODEL)
            vector_store.load(config.VECTOR_STORE_PATH)
            st.session_state.vector_store = vector_store
            
            qa_system = LLMQA() # Now uses OpenRouter
            st.session_state.qa_system = qa_system
            
            st.session_state.loaded = True
            return True
        except Exception as e:
            st.error(f"Error loading: {e}")
            return False
    return False

if not st.session_state.loaded:
    with st.spinner("Auto-loading system..."):
        load_resources()


# Sidebar
with st.sidebar:
    st.title("🤖 Document AI")
    st.info("Powered by Nvidia Nemotron 12B")
    
    if st.session_state.loaded:
        st.success("System Ready")
        if st.button("Clear History"):
            st.session_state.chat_history = []
            st.rerun()
    else:
        st.warning("Index not found.")
        if st.button("Load/Reload System"):
            with st.spinner("Loading embeddings..."):
                if load_resources():
                    st.rerun()

# Main Chat
st.header("📊 Financial Report Analyst")

if st.session_state.loaded:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # Show reasoning if available (only for assistant)
            if msg["role"] == "assistant" and "reasoning" in msg:
                with st.expander("🧠 View Model Reasoning"):
                    st.markdown(msg["reasoning"])
            
            # Show citations
            if "citations" in msg and msg["citations"]:
                with st.expander("📎 Sources"):
                    for c in msg["citations"]:
                        st.caption(f"{c['source']} ({c['type']})")

    query = st.chat_input("Ask a question about the document...")
    
    if query:
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
            
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Search
                results = st.session_state.vector_store.search(query, k=4)
                
                # Generate
                response = st.session_state.qa_system.generate_answer_with_citations(query, results)
                
                # Display
                st.markdown(response['answer'])
                
                if response.get('reasoning'):
                    with st.expander("🧠 View Model Reasoning"):
                        st.markdown(response['reasoning'])
                        
                with st.expander("📎 Sources"):
                    for c in response['citations']:
                        st.markdown(f"**{c['source']}** - relevance: {c['relevance_score']:.2f}")
                
                # Save history
                st.session_state.chat_history.append({
                    "role": "assistant", 
                    "content": response['answer'],
                    "reasoning": response.get('reasoning'),
                    "citations": response['citations']
                })
else:
    st.markdown("### ⚠️ System not initialized")
    st.markdown("Please run `python run_pipeline.py` first to ingest your PDF.")