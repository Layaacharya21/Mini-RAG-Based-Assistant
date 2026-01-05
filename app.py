import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

# Sidebar for API key input
api_key = st.sidebar.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))

if not api_key:
    st.info("Please add your OpenAI API Key to continue.")
    st.stop()

os.environ["OPENAI_API_KEY"] = api_key

# Import LangChain components after API key is set
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader, TextLoader

st.title("Mini RAG-Based GenAI Assistant")

# File uploader for documents
uploaded_files = st.file_uploader("Upload your documents (PDF or TXT)", type=["pdf", "txt"], accept_multiple=True)

# Option to load sample document if no upload
if not uploaded_files:
    sample_path = "data/sample_docs/example.pdf"
    if os.path.exists(sample_path):
        uploaded_files = [open(sample_path, "rb")]

documents = []
if uploaded_files:
    for uploaded_file in uploaded_files:
        # Handle as file-like object
        if isinstance(uploaded_file, str):  # For sample path
            file_path = uploaded_file
        else:
            # Save uploaded file temporarily
            file_path = f"temp_{uploaded_file.name}"
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getvalue())

        # Load based on file type
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif file_path.endswith(".txt"):
            loader = TextLoader(file_path)
        else:
            st.warning(f"Unsupported file type: {os.path.splitext(file_path)[1]}")
            continue

        docs = loader.load()
        documents.extend(docs)

        # Clean up temp file if created
        if not isinstance(uploaded_file, str):
            os.remove(file_path)

# Process documents button
if documents and st.button("Process Documents"):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    
    st.session_state.vectorstore = vectorstore
    st.success("Documents processed successfully!")

# Query input if vectorstore exists
if "vectorstore" in st.session_state:
    query = st.text_input("Ask a question about the documents:")
    
    if query:
        llm = ChatOpenAI(model="gpt-3.5-turbo")
        
        prompt = ChatPromptTemplate.from_template("""
        Answer the following question based only on the provided context. Be concise and accurate.
        
        Context: {context}
        
        Question: {input}
        """)
        
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
        retrieval_chain = create_retrieval_chain(retriever, document_chain)
        
        with st.spinner("Generating answer..."):
            response = retrieval_chain.invoke({"input": query})
        
        st.write("**Answer:**", response["answer"])

else:
    st.info("Upload and process documents to start asking questions.")