import streamlit as st
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langfuse import Langfuse
import tempfile
import os

st.set_page_config(page_title="Document Intelligence Tool", page_icon="📄")
st.title("📄 Document Intelligence Tool")
st.markdown("Upload any business document and ask questions about it")

# Initialize Langfuse
langfuse = Langfuse(
    public_key=os.environ.get("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.environ.get("LANGFUSE_SECRET_KEY"),
    host="https://cloud.langfuse.com"
)

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "document_summary" not in st.session_state:
    st.session_state.document_summary = None

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    if st.session_state.vectorstore is None:
        with st.spinner("Processing your document..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            pages = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500, chunk_overlap=50
            )
            chunks = splitter.split_documents(pages)

            embeddings = GoogleGenerativeAIEmbeddings(
                model="gemini-embedding-001",
                google_api_key=os.environ.get("GOOGLE_API_KEY")
            )
            st.session_state.vectorstore = Chroma.from_documents(
                chunks, embeddings
            )

            llm = ChatGroq(
                model="openai/gpt-oss-120b"
            )
            all_text = " ".join(
                [page.page_content for page in pages]
            )[:3000]
            summary_response = llm.invoke(
                f"Summarize this document in 5 bullet points:\n{all_text}"
            )
            st.session_state.document_summary = summary_response.content

        st.success(f"Document ready! {len(chunks)} chunks processed.")

    if st.session_state.document_summary:
        with st.expander("📋 Document Summary", expanded=True):
            st.write(st.session_state.document_summary)

    for message in st.session_state.chat_history:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.write(message.content)

    question = st.chat_input("Ask anything about the document...")

    if question:
        with st.chat_message("user"):
            st.write(question)

    with st.spinner("Finding answer..."):

        # Start Langfuse trace
        with langfuse.start_as_current_observation(
            as_type="span",
            name="document-qa",
            input={"question": question}
        ) as trace:

            llm = ChatGroq(
                model="openai/gpt-oss-120b"
            )

            # Track retrieval
            with langfuse.start_as_current_observation(
                as_type="span",
                name="retrieval"
            ) as retrieval_span:

                retriever = st.session_state.vectorstore.as_retriever(
                    search_kwargs={"k": 3}
                )

                relevant_chunks = retriever.invoke(question)

                context = "\n".join(
                    [doc.page_content for doc in relevant_chunks]
                )

                retrieval_span.update(
                    output={
                        "chunks_retrieved": len(relevant_chunks)
                    }
                )

            # Build messages
            messages = [
                SystemMessage(
                    content=f"""You are a helpful document assistant.
Answer questions based on this document content:
{context}
If the answer is not in the document say 'I cannot find this information in the document.'"""
                )
            ]

            messages.extend(st.session_state.chat_history)
            messages.append(HumanMessage(content=question))

            # Track LLM generation
            with langfuse.start_as_current_observation(
                as_type="generation",
                name="llm-generation",
                model="openai/gpt-oss-120b"
            ) as generation:

                response = llm.invoke(messages)

                generation.update(
                    output=response.content
                )

            # Update trace
            trace.update(
                output={"answer": response.content}
            )

        # Send data to Langfuse
        langfuse.flush()

    with st.chat_message("assistant"):
        st.write(response.content)

    st.session_state.chat_history.append(
        HumanMessage(content=question)
    )

    st.session_state.chat_history.append(
        AIMessage(content=response.content)
    )
