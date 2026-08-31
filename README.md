# AI Medical Chatbot (MediBot)

A RAG-based medical chatbot built with LangChain, FAISS, and Streamlit. It answers medical questions by retrieving relevant information from medical documents (PDFs) using vector similarity search and generating responses via an OpenAI-compatible LLM.

## How It Works

1. **PDF Ingestion** (`create_memory_for_llm.py`) — Loads PDFs from the `data/` directory, splits them into chunks, generates embeddings using `sentence-transformers/all-MiniLM-L6-v2`, and stores them in a FAISS vector database.
2. **RAG Chain** (`connect_memory_with_llm.py`) — Connects the FAISS vector store with an LLM via a LangChain RetrievalQA chain with a custom medical prompt.
3. **Chat UI** (`medibot.py`) — Streamlit-based chat interface with message history and source document display.

## Setup

### Prerequisites
- Python 3.10+
- An OpenAI-compatible API key (e.g., OpenAI, DeepSeek, or any compatible provider)

### Installation

```bash
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=your_base_url
OPENAI_MODEL=your_model_name
```

### Prepare the Vector Store

Place your medical PDF(s) in the `data/` directory, then run:

```bash
python create_memory_for_llm.py
```

This generates the FAISS vector database in `vectorstore/db_faiss/`.

### Run the Chatbot

```bash
streamlit run medibot.py
```

## Tech Stack

- **LangChain** — RAG orchestration
- **FAISS** — Vector similarity search
- **HuggingFace Embeddings** — `sentence-transformers/all-MiniLM-L6-v2`
- **Streamlit** — Web UI
- **OpenAI-compatible LLM** — Response generation
