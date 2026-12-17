import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Step 1 : Setup LLM (Llama 3.1 via Groq)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables or .env file.")
GROQ_MODEL_NAME = os.environ.get("GROQ_MODEL_NAME", "qwen/qwen3.8-27b")

def load_llm(model_name):
    return ChatGroq(
        model=model_name,
        temperature=0.5,
        max_tokens=512,
        api_key=GROQ_API_KEY,
    )


# Step 2 : connect LLM with FAISS and create chain
DB_FAISS_PATH = str(BASE_DIR / "vectorstore" / "db_faiss")
custom_prompt_template = """
Use the pieces of information provided in the context to answer user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Don't provide anything outside the given context.

Context : {context}
Question : {question}

Start the answer directly. No small talk please.
"""

def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=['context','question'])
    return prompt

# Load Database
if not Path(DB_FAISS_PATH).exists():
    raise FileNotFoundError(f"FAISS vector store not found at {DB_FAISS_PATH}. Run create_memory_for_llm.py first.")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH,embedding_model , allow_dangerous_deserialization=True)

# Create Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(GROQ_MODEL_NAME),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True ,
    chain_type_kwargs={"prompt": set_custom_prompt(custom_prompt_template)}
)

# Now Invoke with single Query
if __name__ == "__main__":
    user_query = input("Write Query Here: ").strip()
    if not user_query:
        raise ValueError("Query cannot be empty.")
    response = qa_chain.invoke({"query": user_query})
    print("RESULT: ", response["result"])
    print("SOURCE DOCUMENTS: ", response["source_documents"])