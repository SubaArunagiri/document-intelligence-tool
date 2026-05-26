import streamlit as st
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import tempfile
import os

st.set_page_config(page_title="Document Intelligence Tool", page_icon="📄")
st.title("📄 Document Intelligence Tool")
st.markdown("Upload any business document and ask questions about it")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    with st.spinner("Processing your document..."):
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(pages)

        embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=os.environ.get("GOOGLE_API_KEY"))
        vectorstore = Chroma.from_documents(chunks, embeddings)

    st.success(f"Document ready! {len(chunks)} chunks processed.")

    question = st.text_input("Ask anything about the document:")

    if question:
        with st.spinner("Finding answer..."):
            llm = ChatGroq(
                model="llama-3.3-70b-versatile",
                api_key=os.environ.get("GROQ_API_KEY")
            )

            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            relevant_chunks = retriever.invoke(question)

            context = "\n".join([doc.page_content for doc in relevant_chunks])
            prompt = f"""Based on this document content:
{context}

Answer this question: {question}"""

            response = llm.invoke(prompt)

        st.markdown("### Answer")
        st.write(response.content)

        st.markdown("### Sources from document")
        for i, doc in enumerate(relevant_chunks):
            with st.expander(f"Source {i+1}"):
                st.write(doc.page_content)

