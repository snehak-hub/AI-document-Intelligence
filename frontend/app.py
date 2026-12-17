
import requests
import streamlit as st


# --------------------------------
# Configuration
# --------------------------------

API_URL = "http://127.0.0.1:8000"


# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="📄",
    layout="wide"
)


# --------------------------------
# Session State
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = ""


# --------------------------------
# Application Header
# --------------------------------

st.title("📄 AI Document Intelligence")
st.caption(
    "Upload your PDF and ask questions using Generative AI and RAG."
)

st.divider()


# --------------------------------
# Sidebar - PDF Upload
# --------------------------------

with st.sidebar:

    st.header("📁 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if st.button(
        "Upload PDF",
        use_container_width=True
    ):

        if uploaded_file is None:

            st.warning("Please select a PDF file first.")

        else:

            try:
                with st.spinner("Processing your PDF..."):

                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    }

                    response = requests.post(
                        f"{API_URL}/documents/upload",
                        files=files,
                        timeout=180
                    )

                    response.raise_for_status()

                    result = response.json()

                    st.session_state.document_uploaded = True
                    st.session_state.uploaded_filename = uploaded_file.name

                    st.success("PDF uploaded successfully!")

                    st.write(
                        f"**Filename:** {uploaded_file.name}"
                    )

                    st.write(
                        f"**Chunks stored:** {result['stored_chunks']}"
                    )

            except requests.exceptions.RequestException as error:

                st.error(f"Upload failed: {error}")

    st.divider()

    st.subheader("📌 Document Status")

    if st.session_state.document_uploaded:

        st.success("Document ready")

        st.write(
            st.session_state.uploaded_filename
        )

    else:

        st.info("No document uploaded in this session.")

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()


# --------------------------------
# Main Chat Interface
# --------------------------------

st.subheader("💬 Chat with your Document")

st.write(
    "Ask questions about your uploaded PDF."
)


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📚 View Sources"):

                for source in message["sources"]:

                    st.write(
                        f"**File:** {source.get('filename', 'Unknown')}"
                    )

                    st.write(
                        f"**Page:** {source.get('page_number', 'Unknown')}"
                    )

                    st.divider()


# --------------------------------
# User Question
# --------------------------------

question = st.chat_input(
    "Ask something about your document..."
)


if question:

    # Display user question

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Call FastAPI and Gemini

    with st.chat_message("assistant"):

        with st.spinner("AI is thinking..."):

            try:

                response = requests.post(
                    f"{API_URL}/documents/ask",
                    json={
                        "question": question,
                        "top_k": 3
                    },
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                answer = result.get(
                    "answer",
                    "No answer received."
                )

                sources = result.get("sources", [])

                st.markdown(answer)

                if sources:

                    with st.expander("📚 View Sources"):

                        for source in sources:

                            st.write(
                                f"**File:** {source.get('filename', 'Unknown')}"
                            )

                            st.write(
                                f"**Page:** {source.get('page_number', 'Unknown')}"
                            )

                            st.divider()

                # Save assistant response

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.exceptions.HTTPError as error:

                try:
                    detail = response.json().get("detail", str(error))
                except ValueError:
                    detail = str(error)

                st.error(f"API Error: {detail}")

            except requests.exceptions.RequestException as error:

                st.error(f"Connection error: {error}")

            except Exception as error:

                st.error(f"Something went wrong: {error}")
