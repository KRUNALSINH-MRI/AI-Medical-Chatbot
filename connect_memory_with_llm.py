import os

from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()


# Step 5: Setup LLM

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")


def load_llm():
    llm = ChatOpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        model=OPENAI_MODEL,
        temperature=0.5,
        max_tokens=512,
    )
    return llm


# Step 6: Connect LLM with FAISS and Create chain

DB_FAISS_PATH = "vectorstore/db_faiss"

CUSTOM_PROMPT_TEMPLATE = """
You are a helpful medical assistant. Use the context provided to answer the user's question accurately.

Use only the information provided in the context to answer the question.

If you don't have enough information in the context to answer the question, respond with "I don't know."

Do not make up information.
Do not provide information outside of the context.

Context:
{context}

Question:
{question}

Answer:
"""


def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=custom_prompt_template
    )
    return prompt


# Load FAISS database

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)


# Create RetrievalQA chain with custom prompt

qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    chain_type_kwargs={
        "prompt": set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)
    }
)


# Invoke with a single query

user_query = input("Enter your question: ")

response = qa_chain.invoke({
    "query": user_query
})

print("\nResult:")
print(response["result"])

print("\nSource Documents:")
for doc in response["source_documents"]:
    print(doc.page_content)
    print("-" * 80)