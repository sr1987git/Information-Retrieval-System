import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter

#from langchain_classic.chains import ConversationalRetrievalChain
#from langchain.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory


from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI


from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError ("Google API Key not found in environment variables.")

os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

def get_text_chunks(text):
    if not text:
        return[]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=20
    )
    chunks = text_splitter.split_text(text)
    #chunks = [chunks.strip() for chunk in chunks if chunks and chunks.strip()]
    return chunks

#This is a comment


def get_vector_store(text_chunks):
    if not text_chunks:
        raise ValueError(
            "No valid text chunks were created. The PDF may be empty, scanned, or text extraction failed."
        )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    return vector_store


   
def get_conversational_chain(vector_store):
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3) #palm2
    
    # 1. Define the prompt to re-write the question with history
    rephrase_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        ("human", "Given the above conversation, generate a search query to look up in order to get information relevant to the conversation")
    ])
    
    # 2. Create the retriever that understands history
    retriever = create_history_aware_retriever(llm, vector_store.as_retriever(), rephrase_prompt)
    
    # 3. Define the final answer prompt
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the user's questions based on the context: {context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    # 4. Create the final chain
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(retriever, question_answer_chain)
    