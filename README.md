# Mini RAG-Based GenAI Assistant

A simple yet powerful Retrieval-Augmented Generation (RAG) application that lets users upload documents (PDF/TXT) and ask natural language questions. Answers are grounded in the uploaded content instead of generic hallucinations.

Perfect demonstration of core GenAI concepts: document ingestion, chunking, embeddings, vector search, and context-aware generation.

## Features
- Upload multiple PDF or TXT files
- Automatic document processing and chunking
- Persistent in-session vector store (ChromaDB)
- Context-aware answers using OpenAI GPT-3.5-turbo
- Clean Streamlit interface
- Supports sample document out-of-the-box for instant testing

## Tech Stack
- **Frontend**: Streamlit
- **RAG Framework**: LangChain
- **Vector Store**: ChromaDB
- **Embeddings & LLM**: OpenAI
- **Document Loading**: PyPDFLoader (pypdf)

## How It Works
1. Documents are loaded and split into chunks
2. Chunks are embedded using OpenAI embeddings
3. Embeddings are stored in an in-memory Chroma vector database
4. User query retrieves the most relevant chunks
5. LLM generates an answer using only the retrieved context

## How to Run Locally

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/mini-rag-genai-assistant.git
cd mini-rag-genai-assistant

# Install dependencies
pip install -r requirements.txt

# Create .env file (optional, or enter key in sidebar)
echo "OPENAI_API_KEY=your_key_here" > .env

# Run the app
streamlit run app.py