import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# --- Configuration ---
PROMPT_PATH = "system_prompt.txt"
KB_PATH = "data/knowlage_it_helpdesk.txt"
FAISS_PATH = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.3-70b-versatile" # A fast and popular model on Groq

# Text Splitter Configuration
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

def get_system_prompt():
    """Reads the system prompt from a file."""
    try:
        with open(PROMPT_PATH, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        # Fallback prompt if the file is not found
        return """You are a helpful assistant. Answer the user's question based on the provided context.
                <context>
                {context}
                </context>

                <question>
                {question}
                </question>

                <answer>"""

def build_rag_pipeline():
    """
    Builds and returns a RAG (Retrieval-Augmented Generation) pipeline.

    This function handles data loading, embedding creation, vector store setup,
    and building the QA chain.
    """
    # Load environment variables from the .env file
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables. Please create a .env file and add it.")

    # 1. Load the knowledge base document
    if not os.path.exists(KB_PATH):
        raise FileNotFoundError(f"Knowledge Base file not found at path: {KB_PATH}")
    loader = TextLoader(file_path=KB_PATH, encoding="utf-8")
    documents = loader.load()

    # 2. Split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n---", "\n\n", "\n", " ", ""]
    )
    docs = text_splitter.split_documents(documents)

    # 3. Create the embeddings model
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'} # Use CPU for broader compatibility
    )

    # 4. Create and save/load the FAISS vector store
    if os.path.exists(FAISS_PATH):
        vector_store = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        vector_store = FAISS.from_documents(docs, embeddings)
        vector_store.save_local(FAISS_PATH)

    # 5. Create the retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    # 6. Define the LLM
    llm = ChatGroq(
        api_key=api_key,
        model="llama-3.3-70b-versatile",
        temperature=0.3 # Low temperature is good for fact-based answers from RAG
        )

    # 7. Create the prompt template from the system prompt file
    template = get_system_prompt()
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])

    # 8. Build the RetrievalQA chain
    rag_pipeline = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True  # Add this to get the source documents
    )

    return rag_pipeline
