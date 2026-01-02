# ===============================
# RAG LOCAL 100 % GRATIS
# ===============================

# ===============================
# DOCUMENT LOADING
# ===============================
from langchain_community.document_loaders import TextLoader



loader = TextLoader("./data/spain_History.txt")
documents = loader.load()

# ===============================
# TEXT SPLITTING
# ===============================
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""]
)

docs = text_splitter.split_documents(documents)

# ===============================
# LOCAL EMBEDDINGS (HUGGINGFACE)
# ===============================
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# ===============================
# VECTOR STORE (FAISS)
# ===============================
from langchain_community.vectorstores import FAISS

vector_db = FAISS.from_documents(docs, embeddings)
retriever = vector_db.as_retriever()

# ===============================
# LLM LOCAL (OLLAMA)
# ===============================
from langchain_community.chat_models import ChatOllama

llm = ChatOllama(
    model="llama3",
    temperature=0
)



# ===============================
# PROMPT
# ===============================
from langchain_core.prompts import ChatPromptTemplate

template = """
Answer the question using ONLY the following context.

Context:
{context}

Question:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)

# ===============================
# RAG CHAIN (LCEL)
# ===============================
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ===============================
# QUERY
# ===============================
question = "Who was el cid?"

response = rag_chain.invoke(question)

print("\n==============================")
print("QUESTION:")
print(question)
print("\nANSWER:")
print(response)
print("==============================\n")