import os
import streamlit as st

from dotenv import load_dotenv

from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI


# Load environment variables
load_dotenv()


# FAISS vector database path
DB_FAISS_PATH = "vectorstore/db_faiss"


# Load environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")


@st.cache_resource
def get_vectorstore():
    """
    Load the existing FAISS vector database.
    """

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )

    return db


def set_custom_prompt(custom_prompt_template):
    """
    Create the custom prompt used by the RAG chain.
    """

    prompt = PromptTemplate(
        template=custom_prompt_template,
        input_variables=["context", "question"]
    )

    return prompt


def load_llm():
    """
    Load the OpenAI-compatible LLM using credentials
    from the .env file.
    """

    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not configured.")

    if not OPENAI_BASE_URL:
        raise ValueError("OPENAI_BASE_URL is not configured.")

    if not OPENAI_MODEL:
        raise ValueError("OPENAI_MODEL is not configured.")

    llm = ChatOpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        model=OPENAI_MODEL,
        temperature=0.5,
        max_tokens=512,
    )

    return llm


def main():

    st.title("MediBot")
    st.write("Ask questions based on the medical documents.")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    user_query = st.chat_input("Ask your medical question...")

    if user_query:

        # Display user message
        with st.chat_message("user"):
            st.markdown(user_query)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_query
            }
        )

        CUSTOM_PROMPT_TEMPLATE = """
You are MediBot, a helpful medical assistant.

Answer the user's question using the information available in the provided context.

IMPORTANT RULES:
1. Use the provided context as your primary source of information.
2. Combine relevant information from ALL provided context sections when answering.
3. If the context provides a partial answer, give the information that is supported by the context.
4. Do NOT say "I don't know" if the context contains useful information that can answer any part of the question.
5. Only say "I don't know based on the provided medical documents." when the context contains no relevant information about the user's question.
6. Do not invent or assume medical facts that are not supported by the context.
7. Give a clear and concise answer.
8. Do not repeat the context unnecessarily.

Context:
{context}

Question:
{question}

Answer:
"""

        try:

            # Load FAISS vector database
            vectorstore = get_vectorstore()

            if vectorstore is None:
                st.error("Failed to load the vector store.")
                return

            # Load LLM
            llm = load_llm()

            # Create RetrievalQA chain
            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vectorstore.as_retriever(
                    search_kwargs={"k": 5}
                ),
                return_source_documents=True,
                chain_type_kwargs={
                    "prompt": set_custom_prompt(
                        CUSTOM_PROMPT_TEMPLATE
                    )
                }
            )

            # Invoke RAG chain
            response = qa_chain.invoke(
                {
                    "query": user_query
                }
            )

            result = response["result"]
            source_documents = response["source_documents"]

            # Display answer
            with st.chat_message("assistant"):
                st.markdown(result)

                # Display source documents
                with st.expander("Source Documents"):
                    for i, doc in enumerate(source_documents, start=1):
                        st.markdown(f"**Source {i}**")
                        st.write(doc.page_content)

            # Save assistant response to chat history
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result
                }
            )

        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
