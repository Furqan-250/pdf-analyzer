"""
PDF Analyzer with LangChain + Groq
Python 3.12.10 Compatible
"""

import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
import tempfile

# Page config
st.set_page_config(page_title="PDF Analyzer", page_icon="📄", layout="wide")
st.title("📄 PDF Analyzer with LangChain + Groq")

# Sidebar for API key
with st.sidebar:
    st.header("⚙️ Configuration")
    groq_api_key = st.text_input(
        "Groq API Key", 
        type="password",
        help="Get your API key from console.groq.com"
    )
    
    model_choice = st.selectbox(
    "Select Model",
    [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768"
    ]
)

    
    chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk Overlap", 0, 500, 100, 50)

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file is not None and groq_api_key:
    
    # Process PDF button
    if st.button("🔄 Process PDF", type="primary"):
        
        with st.spinner("Processing PDF..."):
            try:
                # Save uploaded file to temporary location
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_file_path = tmp_file.name
                
                # Load PDF
                with st.status("Loading PDF...", expanded=True) as status:
                    st.write("📖 Reading PDF file...")
                    loader = PyPDFLoader(tmp_file_path)
                    documents = loader.load()
                    st.write(f"✅ Loaded {len(documents)} pages")
                    
                    # Split text
                    st.write("✂️ Splitting text into chunks...")
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap
                    )
                    texts = text_splitter.split_documents(documents)
                    st.write(f"✅ Created {len(texts)} text chunks")
                    
                    # Create embeddings
                    st.write("🧠 Creating embeddings...")
                    embeddings = HuggingFaceEmbeddings(
                        model_name="all-MiniLM-L6-v2"
                    )
                    vectorstore = FAISS.from_documents(texts, embeddings)
                    st.write("✅ Vector store created")
                    
                    # Setup QA chain
                    st.write("🔗 Setting up QA chain...")
                    llm = ChatGroq(
                        groq_api_key=groq_api_key,
                        model_name=model_choice,
                        temperature=0.3
                    )
                    
                    qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        chain_type="stuff",
                        retriever=vectorstore.as_retriever(
                            search_kwargs={"k": 3}
                        ),
                        return_source_documents=True
                    )
                    
                    # Store in session state
                    st.session_state['qa_chain'] = qa_chain
                    st.session_state['vectorstore'] = vectorstore
                    st.session_state['processed'] = True
                    
                    status.update(label="✅ PDF processed successfully!", state="complete")
                
                # Clean up temp file
                os.unlink(tmp_file_path)
                
                st.success("🎉 Ready to answer questions!")
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

with col2:
    st.subheader("💬 Ask Questions")
    
    if 'processed' in st.session_state and st.session_state['processed']:
        
        query = st.text_input(
            "Enter your question:",
            placeholder="What is this document about?"
        )
        
        if st.button("🔍 Get Answer", type="primary") and query:
            with st.spinner("Generating answer..."):
                try:
                    # Get answer
                    result = st.session_state['qa_chain']({"query": query})
                    
                    # Display answer
                    st.subheader("💡 Answer:")
                    st.write(result['result'])
                    
                    # Display source documents
                    if 'source_documents' in result:
                        with st.expander("📚 Source Documents"):
                            for i, doc in enumerate(result['source_documents']):
                                st.markdown(f"**Source {i+1}:**")
                                st.text(doc.page_content[:300] + "...")
                                st.divider()
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    else:
        st.info("👈 Please upload and process a PDF first")

# Warning for missing API key
if uploaded_file and not groq_api_key:
    st.warning("⚠️ Please enter your Groq API key in the sidebar")

# Footer
st.divider()
with st.expander("ℹ️ How to use"):
    st.markdown("""
    **Steps:**
    1. Enter your Groq API key in the sidebar
    2. Upload a PDF file
    3. Click "Process PDF" to analyze it
    4. Ask questions about the content
    
    **Features:**
    - Uses LangChain for document processing
    - FAISS for vector storage
    - Groq for fast AI responses
    - Shows source documents used
    """)

st.caption("Built with LangChain, Groq, and Streamlit | Python 3.12.10")