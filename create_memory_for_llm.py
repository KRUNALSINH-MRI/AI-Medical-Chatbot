from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# Step 1: Load raw PDF(s)

DATA_PATH = "data/"

def load_pdf_files(data):
    loader = DirectoryLoader(data, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents

documents = load_pdf_files(DATA_PATH)
# print("Length of documents:", len(documents))


# Step 2: Create Chunks from the loaded PDFs

def create_chunks(extrated_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    text_chunks = text_splitter.split_documents(extrated_data)
    return text_chunks

text_chunks = create_chunks(documents)
# print("Length of text chunks:", len(text_chunks))


# Step 3: Create Vector Embeddings from the Chunks

def get_embedding_model():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embedding_model

embedding_model = get_embedding_model()


# Step 4: Store the Vector Embeddings in FAISS

DB_FAISS_PATH = "vectorstore/db_faiss"

def store_in_faiss(text_chunks, embedding_model, db_path):
    db = FAISS.from_documents(text_chunks, embedding_model)
    db.save_local(db_path)

store_in_faiss(text_chunks, embedding_model, DB_FAISS_PATH)