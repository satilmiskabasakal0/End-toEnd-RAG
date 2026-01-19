import streamlit as st
from backend import RAGPipeline

# Page Configuration
st.set_page_config(page_title="Gemini RAG Assistant", layout="wide", page_icon="🤖")

# Initialize Backend (Cached to prevent reloading on every interaction)
@st.cache_resource
def get_pipeline():
    try:
        return RAGPipeline()
    except Exception as e:
        st.error(f"Failed to initialize system: {e}")
        return None

pipeline = get_pipeline()

# --- SIDEBAR: DOCUMENT MANAGEMENT ---
with st.sidebar:
    st.header("📂 Knowledge Base")
    
    # File Uploader
    uploaded_files = st.file_uploader("Upload PDF Documents", type=["pdf"], accept_multiple_files=True)
    
    if uploaded_files and st.button("Process & Ingest"):
        if pipeline:
            progress_bar = st.progress(0)
            for idx, pdf in enumerate(uploaded_files):
                with st.spinner(f"Processing {pdf.name}..."):
                    num_chunks = pipeline.ingest_pdf(pdf)
                st.success(f"✅ {pdf.name} added ({num_chunks} chunks)")
                progress_bar.progress((idx + 1) / len(uploaded_files))
            st.rerun()

    st.divider()
    
    # File List & Deletion
    st.subheader("Stored Documents")
    if pipeline:
        files = pipeline.list_files()
        if files:
            for file in files:
                col1, col2 = st.columns([0.8, 0.2])
                col1.text(file)
                if col2.button("🗑️", key=file, help="Delete file"):
                    pipeline.delete_file(file)
                    st.toast(f"{file} deleted.")
                    st.rerun()
        else:
            st.info("No documents found.")

# --- MAIN AREA: CHAT INTERFACE ---
st.title("🤖 Advanced RAG Assistant")
st.caption("Powered by Gemini 1.5 Flash & ChromaDB")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input Handling
if prompt := st.chat_input("Ask a question about your documents..."):
    if not pipeline:
        st.error("System is not initialized. Check API Key.")
        st.stop()

    # Display User Message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Prepare History Context
    history_str = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages[-3:]])

    # Generate Response
    with st.spinner("Thinking..."):
        response_text, sources = pipeline.query(prompt, history_str)

    # Display AI Response
    with st.chat_message("assistant"):
        st.markdown(response_text)
        if sources:
            st.caption(f"📚 Sources: {', '.join(sources)}")
    
    st.session_state.messages.append({"role": "assistant", "content": response_text})