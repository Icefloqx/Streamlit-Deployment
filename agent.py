"""
agent.py — Core RAG pipeline for DocuMind
=========================================
Flow:
  PDF → extract text → split into chunks → embed with OpenAI
  → store in FAISS vector DB → retrieve relevant chunks on query
  → send chunks + question to GPT → return answer + sources
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate


# ── Prompt template ────────────────────────────────────────────────────────────
# This tells the LLM exactly how to behave when answering questions
QA_PROMPT = PromptTemplate(
    input_variables=["context", "question", "chat_history"],
    template="""You are DocuMind, a helpful AI assistant that answers questions about documents.

Use ONLY the context below to answer. If the answer is not in the context, say:
"I couldn't find that in the document. Try rephrasing or ask about something else."

Always be clear, concise, and cite which part of the document you're drawing from.

Chat history:
{chat_history}

Relevant document context:
{context}

Question: {question}

Answer:"""
)


def build_qa_chain(pdf_path: str) -> ConversationalRetrievalChain:
    """
    Builds the full RAG pipeline from a PDF file path.

    Steps:
    1. Load PDF pages
    2. Split into overlapping chunks
    3. Embed chunks using OpenAI embeddings
    4. Store embeddings in a FAISS vector index
    5. Build a conversational retrieval chain with memory
    """

    # STEP 1: Load the PDF
    # PyPDFLoader reads each page as a separate document
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    # STEP 2: Split into chunks
    # chunk_size=800  → each chunk is ~800 characters
    # chunk_overlap=100 → chunks overlap by 100 chars so context isn't cut off
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(pages)

    # STEP 3: Create embeddings
    # OpenAI turns each text chunk into a vector (list of numbers)
    # that captures the meaning of the text
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # STEP 4: Store in FAISS vector database
    # FAISS is a local, fast, free vector store — no external DB needed
    vector_store = FAISS.from_documents(chunks, embeddings)

    # STEP 5: Build the conversational chain
    # Memory keeps track of the conversation history
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # The LLM that will generate the final answers
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",   # cheap and fast; swap for gpt-4 for better answers
        temperature=0.2,          # low temperature = more factual, less creative
    )

    # Tie everything together into a chain
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}  # retrieve top 4 most relevant chunks
        ),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
    )

    return qa_chain


def ask_question(qa_chain: ConversationalRetrievalChain, question: str) -> dict:
    """
    Sends a question through the RAG chain and returns a clean result dict.

    Returns:
        {
            "answer": "The answer text...",
            "sources": [{"page": 3, "content": "chunk text..."}, ...]
        }
    """
    result = qa_chain.invoke({"question": question})

    # Extract source chunks for citation
    sources = []
    for doc in result.get("source_documents", []):
        sources.append({
            "page": doc.metadata.get("page", "?") + 1,  # 0-indexed → 1-indexed
            "content": doc.page_content,
        })

    return {
        "answer": result["answer"],
        "sources": sources,
    }
