#load API key
from dotenv import load_dotenv
load_dotenv()

# loading documents
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from pathlib import Path

def load_document(file_path):

    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        loader = PyPDFLoader(str(file_path))

    elif extension == ".txt":
        loader = TextLoader(str(file_path), encoding="utf-8")

    else:
        raise ValueError("Only PDF and TXT files are supported.")

    documents = loader.load()
    return documents


# text splitting/chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    chunks = splitter.split_documents(documents)
    return chunks


# vector storage and embedding
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    collection_name="study_documents",
    embedding_function=embedding_model,
    persist_directory="chroma-db"
)


# document ingestion
def ingest_document(file_path):

    documents = load_document(file_path)
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No extractable text found.")

    vectorstore.add_documents(chunks)

    return len(chunks)


# retrieving
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 6, "fetch_k": 30}
)


# model
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="openai/gpt-oss-120b",
    model_provider="groq"
)


# prompt template
from langchain_core.prompts import ChatPromptTemplate

prompt_template = ChatPromptTemplate.from_messages([
    ("system", """You are an intelligent AI Study Assistant.

Answer questions using the retrieved context.

- Do not invent facts or formulas.
- If information is unavailable, say so.
- Explain concepts in simple language.
- Preserve technical terminology.
- Cite source documents and page numbers when available.
"""),

    ("human", """
Retrieved Context:
{loaded_chunks}

Student's Question:
{user_input}
""")
])


# RAG response
def ask_question(user_input):

    result = retriever.invoke(user_input)

    if not result:
        return "No relevant information found in your documents."

    final_input = prompt_template.invoke({
        "loaded_chunks": result,
        "user_input": user_input
    })

    response = model.invoke(final_input)

    return response.content
