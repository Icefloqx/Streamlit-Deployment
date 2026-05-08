# DocuMind — Smart Document Q&A Agent

Upload any PDF. Ask questions in plain English. Get answers with source references.

Built with **LangChain**, **FAISS**, **OpenAI**, and **Streamlit**.

---

## What it does

- Upload a PDF (research paper, financial report, contract, CV — anything)
- The agent reads, chunks, and indexes the document using vector embeddings
- Ask any question in plain English — the agent retrieves the most relevant sections and answers using GPT
- Answers include source page references
- Full conversation memory — ask follow-up questions naturally

---

## Tech Stack

| Layer | Tool |
|---|---|
| PDF reading | `PyPDF` |
| Text chunking | `LangChain RecursiveCharacterTextSplitter` |
| Embeddings | `OpenAI text-embedding-3-small` |
| Vector store | `FAISS (local, free)` |
| LLM | `GPT-3.5-turbo` |
| Conversation memory | `LangChain ConversationBufferMemory` |
| Web interface | `Streamlit` |

---

## Project Structure

```
docqa_agent/
├── app.py              # Streamlit UI
├── agent.py            # RAG pipeline (load → chunk → embed → retrieve → answer)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore
└── .streamlit/
    └── secrets.toml.example   # For Streamlit Cloud deployment
```

---

## Local Setup (Step by Step)

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/docqa-agent.git
cd docqa-agent
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your OpenAI API key
```bash
cp .env.example .env
# Open .env and replace sk-your-key-here with your real key
```
Get a free API key at: https://platform.openai.com/api-keys

### 5. Run the app
```bash
streamlit run app.py
```
The app opens at http://localhost:8501

---

## Deploy to Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to https://share.streamlit.io
3. Click **New app** → connect your GitHub repo
4. Set **Main file path** to `app.py`
5. Under **Advanced settings → Secrets**, add:
   ```
   OPENAI_API_KEY = "sk-your-key-here"
   ```
6. Click **Deploy** — live in ~2 minutes!

---

## How the RAG Pipeline Works

```
PDF file
   ↓
Extract text (PyPDF)
   ↓
Split into chunks of ~800 characters with 100-char overlap
   ↓
Embed each chunk → vector (OpenAI text-embedding-3-small)
   ↓
Store vectors in FAISS index (local, in memory)
   ↓
User asks a question
   ↓
Embed the question → query vector
   ↓
FAISS finds top 4 most similar chunks
   ↓
Send chunks + question + chat history → GPT-3.5-turbo
   ↓
Return answer + source page numbers
```

---

## Built by Brian Gichuki

Junior Data Scientist | ML/AI Engineer | Nairobi, Kenya

- GitHub: https://github.com/Icefloqx
- Email: icefloqxbrian@gmail.com
