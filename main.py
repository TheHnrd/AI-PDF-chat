import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
import os
import streamlit as st
from PyPDF2 import PdfReader
from langchain_community.llms import OpenAI
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_text_splitters import CharacterTextSplitter


load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

def load_pdf(file):
    reader = PdfReader(file)
    text = ""

    for page in reader.pages:
        text += page.extract_text()

    return text
    

st.title("AI PDF Reader")

uploaded_file = st.file_uploader("Upload a PDF ", type="pdf")

if uploaded_file:
    pdf_text = load_pdf(uploaded_file)
    text_splitter = CharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
    chunks = text_splitter.split_text(pdf_text)
    embeddings = OpenAIEmbeddings()
    docsearch = FAISS.from_texts(chunks, embeddings)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.4, max_tokens=1000)
    qa_chain = ConversationalRetrievalChain.from_llm(llm = llm, retriever = docsearch.as_retriever() )
    st.success("PDF Loaded and system is ready")

    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    question = st.text_input("ask a question about the PDF: ")

    if question:
        result = qa_chain({"question" : question, "chat_history" : st.session_state.chat_history})
        st.session_state.chat_history.append((question, result["answer"]))
        st.write("**Answer**", result["answer"])