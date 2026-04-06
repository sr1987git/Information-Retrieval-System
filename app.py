import streamlit as st
import time
from src.helper import get_pdf_text
from src.helper import get_text_chunks
from src.helper import get_conversational_chain
from src.helper import get_vector_store



def user_input(user_question):
    # 1. Initialize chat_history if it doesn't exist yet
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # 2. Call the chain (Note: using the consistent variable name)
    response = st.session_state.conversation.invoke({
        "input": user_question, 
        "chat_history": st.session_state.chat_history
        #This is a comment added to check push 
    })

    # 3. Update the history with the new exchange
    # The new retrieval chain returns an "answer" string
    st.session_state.chat_history.append(("human", user_question))
    st.session_state.chat_history.append(("ai", response["answer"]))

    # 4. Display the conversation
    for role, message in st.session_state.chat_history:
        if role == "human":
            st.write(f"User: {message}")
        else:
            st.write(f"Reply: {message}")




def main():
    st.set_page_config("Information Retrieval")
    st.header("Information Retrieval System💁")

    # Initialize session state variables if they don't exist
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # Initialize as an empty list, not None

    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question:
        if st.session_state.conversation is not None:
            user_input(user_question)
        else:
            st.warning("Please upload and process your PDF files first to initialize the conversation.")

    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader("Upload your PDF Files and Click on the Submit & Process Button", accept_multiple_files=True)
        if st.button("Submit & Process"):
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                #print("Total extracted text length:", len(raw_text))
                #print("Total chunks:", len(text_chunks))
                #print("First 3 chunks:", text_chunks[:3])
                vector_store = get_vector_store(text_chunks)
                st.session_state.conversation = get_conversational_chain(vector_store)
                st.success("Done")

if __name__ == "__main__":
    main()