
import streamlit as st
import os
import tempfile

from backend import ingest_document, ask_question


# Page configuration
st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📚",
    layout="wide"
)


# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []


# Title
st.title("📚 AI Study Assistant")
st.caption("Your personal AI-powered study companion")


# Sidebar
with st.sidebar:

    st.header("📂 Document Library")

    uploaded_files = st.file_uploader(
        "Upload your study materials",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):

        if not uploaded_files:
            st.warning("Please upload a PDF or TXT file.")

        else:

            for uploaded_file in uploaded_files:

                try:
                    # Save uploaded file temporarily
                    suffix = os.path.splitext(uploaded_file.name)[1]

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    with st.spinner(f"Processing {uploaded_file.name}..."):

                        chunks = ingest_document(temp_path)

                    st.success(
                        f"{uploaded_file.name}: {chunks} chunks stored!"
                    )

                    os.remove(temp_path)

                except Exception as e:
                    st.error(f"Error: {e}")

    st.divider()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
user_input = st.chat_input("Ask something about your study materials...")

if user_input:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                response = ask_question(user_input)
                st.markdown(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:
                st.error(f"Error: {e}")
