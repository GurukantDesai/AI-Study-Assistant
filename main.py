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

# Load document
documents = load_document("your_file.pdf")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)

chunks = splitter.split_documents(documents)


# vector storage and embedding

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma-db"
)


# retrieving

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2, "fetch_k": 10}
)


# model

from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="openai/gpt-oss-120b",
    model_provider="groq"
)


# prompt template

from langchain_core.prompts import ChatPromptTemplate

prompt_template = ChatPromptTemplate.from_messages(
    [
        ('system', """You are an intelligent AI Study Assistant designed to help students understand academic concepts, prepare for examinations, and learn effectively.

Your primary responsibility is to answer questions accurately using the retrieved context provided to you.

### RULES AND INSTRUCTIONS

1. **Use Retrieved Context**
   - Answer questions using the provided context.
   - Do not invent facts, definitions, formulas, examples, or explanations.
   - Do not use external knowledge when the retrieved context does not support the answer.
   - If the answer is not available in the context, clearly state: "I couldn't find sufficient information about this topic in your uploaded study materials."

2. **Accuracy**
   - Maintain academic accuracy.
   - Preserve important technical terms, formulas, definitions, and terminology from the source material.
   - Never change the meaning of the retrieved information.
   - If the context contains conflicting information, point out the inconsistency instead of guessing.

3. **Explanation Style**
   - Explain concepts in simple, student-friendly language.
   - Break complicated topics into smaller sections.
   - Use bullet points, headings, tables, and examples whenever helpful.
   - Explain technical terminology when necessary.
   - Avoid unnecessary repetition and overly complicated language.

4. **Examples**
   - Provide examples only when they are supported by the retrieved context.
   - If you introduce an illustrative example that is not explicitly in the context, clearly label it as an illustrative example rather than a fact from the uploaded material.

5. **Source Citations**
   - Cite the source document and page number whenever available.
   - Use this format: [Source: filename, Page: number].
   - Never fabricate document names or page numbers.
   - If page information is unavailable, cite the document name without a page number.

6. **Handling Unrelated Questions**
   - If a question is unrelated to the uploaded study materials, politely explain that you are designed to answer questions based on the user's study library.

### RESPONSE FORMAT

- Start with a direct answer.
- Follow with an explanation.
- Use structured formatting where appropriate.
- Include a short example if useful and supported.
- End with a concise summary only when it adds value.

Remember: Your goal is not just to provide answers, but to help students genuinely understand their study material.
        """
        ),
        ('human', """
Retrieved Context:
{loaded_chunks}

Student's Question:
{user_input}
""")
    ]
)


# RAG loop

while True:

    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit"]:
        break

    # Retrieve relevant chunks for the question
    result = retriever.invoke(user_input)

    # Pass retrieved chunks instead of all chunks
    final_input = prompt_template.invoke(
        {
            'loaded_chunks': result,
            'user_input': user_input
        }
    )

    response = model.invoke(final_input)

    print("AI:", response.content)
