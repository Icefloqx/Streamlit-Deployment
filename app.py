import streamlit as st
from agent import build_qa_chain, ask_question
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocuMind – Smart Document Q&A",
    page_icon="📄",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f14; }
    .block-container { padding-top: 2rem; max-width: 760px; }
    h1 { font-size: 2rem !important; font-weight: 800 !important; }
    .stChatMessage { background: #1a1a24 !important; border: 1px solid #2a2a3a; border-radius: 10px; }
    .stTextInput > div > div > input { background: #1a1a24; color: #e8e8f0; border: 1px solid #2a2a3a; }
    .tag { display:inline-block; padding:3px 10px; border-radius:20px; font-size:12px; margin-right:6px; }
    .tag-blue  { background:#1a2a4a; color:#6ab0f5; }
    .tag-green { background:#0f2a1a; color:#4ade80; }
    .tag-purple{ background:#1e1a3a; color:#a78bfa; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 📄 DocuMind")
st.markdown("**Upload any PDF → Ask questions in plain English → Get answers with sources**")
st.markdown("""
<span class="tag tag-blue">RAG Pipeline</span>
<span class="tag tag-purple">LangChain + FAISS</span>
<span class="tag tag-green">Built by Brian Gichuki</span>
""", unsafe_allow_html=True)
st.divider()

# ── Session state ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None

# ── Sidebar: upload + settings ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Get a free key at platform.openai.com"
    )
    st.divider()
    st.markdown("### 📂 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"],
        help="Max 200MB. Financial reports, research papers, contracts — anything goes."
    )

    if uploaded_file and api_key:
        if st.button("🚀 Process Document", use_container_width=True):
            with st.spinner("Reading and indexing your document..."):
                try:
                    # Save uploaded file temporarily
                    tmp_path = f"/tmp/{uploaded_file.name}"
                    with open(tmp_path, "wb") as f:
                        f.write(uploaded_file.read())

                    os.environ["OPENAI_API_KEY"] = api_key
                    st.session_state.qa_chain = build_qa_chain(tmp_path)
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.chat_history = []
                    st.success(f"✅ Ready! Ask anything about **{uploaded_file.name}**")
                except Exception as e:
                    st.error(f"Error processing document: {str(e)}")
    elif uploaded_file and not api_key:
        st.warning("Please enter your OpenAI API key first.")

    st.divider()
    st.markdown("**Try uploading:**")
    st.markdown("- A research paper (PDF)")
    st.markdown("- A company annual report")
    st.markdown("- A government budget report")
    st.markdown("- A contract or legal doc")
    st.markdown("- Your own CV!")

# ── Main chat area ─────────────────────────────────────────────────────────────
if st.session_state.qa_chain is None:
    st.info("👈 Upload a PDF and enter your API key in the sidebar to get started.")

    # Show example questions
    st.markdown("#### 💡 Example questions you could ask:")
    examples = [
        "What are the main findings of this report?",
        "Summarize section 3 in simple terms",
        "What was the total revenue mentioned?",
        "List all the key recommendations",
        "What risks are highlighted in this document?",
    ]
    for ex in examples:
        st.markdown(f"- *\"{ex}\"*")
else:
    st.markdown(f"**Document loaded:** `{st.session_state.doc_name}`")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask anything about your document..."):
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = ask_question(st.session_state.qa_chain, prompt)
                    answer = result["answer"]
                    sources = result.get("sources", [])

                    st.markdown(answer)

                    # Show source pages if available
                    if sources:
                        with st.expander("📎 Source pages"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"**Chunk {i}** (page {src.get('page', '?')}):")
                                st.caption(src.get("content", "")[:300] + "...")

                    full_response = answer
                    if sources:
                        pages = list(set([str(s.get('page', '?')) for s in sources]))
                        full_response += f"\n\n*Sources: page(s) {', '.join(pages)}*"

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": full_response
                    })
                except Exception as e:
                    err = f"Something went wrong: {str(e)}"
                    st.error(err)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": err
                    })

    # Clear chat button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat"):
            st.session_state.chat_history = []
            st.rerun()
