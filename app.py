import streamlit as st
from src.document_loader import load_pdf
from src.text_splitter import split_text
from src.embeddings import create_vector_store
from src.qa_chain import get_answer

st.set_page_config(page_title="AI Student Assistant")

st.title("AI Student Assistant")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is not None:

    # Load PDF
    text = load_pdf(uploaded_file)

    # Split into chunks
    chunks = split_text(text)

    # Create vector database
    vectorstore = create_vector_store(chunks)

    st.success("PDF processed successfully!")

    # Ask question
    question = st.text_input("Ask a question from the PDF")

    if question:

        with st.spinner("Thinking..."):
            answer = get_answer(vectorstore, question)

        st.subheader("Answer")
        st.write(answer)