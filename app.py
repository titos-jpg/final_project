import streamlit as st
from rag_pipeline import build_rag_pipeline

st.set_page_config(
    page_title="IT Helpdesk Assistant",
    page_icon="🤖",
    layout="wide"
)

# Welcome message content, defined once for consistency
INITIAL_GREETING = """
Hello! I am the IT Helpdesk Assistant for PT SITK. How can I help you with your IT issue?

Here are a few example questions you can ask:

> **Performance & System**
>
> *"My computer is very slow, what should I do?"*

> **Account & Access**
>
> *"How do I reset my office account password?"*

> **Network**
>
> *"I can't connect to the WiFi."*
"""

# --- Sidebar ---
with st.sidebar:
    # You can add your company logo here. Example:
    # st.image("YOUR_COMPANY_LOGO_URL.png")
    st.header("ℹ️ About This Assistant")
    st.info(
        "This assistant is designed to help you find solutions "
        "for common IT problems based on the internal Knowledge Base of PT SITK. "
        "Just ask your question in the chat."
    )

    st.markdown("---")
    st.header("🏷️ Question Categories")
    st.success(
        """
        You can ask about various topics, such as:
        - **Hardware:** Laptops, printers, monitors.
        - **Software:** Application errors, Windows updates.
        - **Network:** WiFi, VPN, slow internet.
        - **Accounts & Access:** Password resets, locked accounts.
        - **Email:** Can't send/receive emails.
        - **Security:** Phishing, malware.
        """
    )

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        # Reset chat history to its initial state
        st.session_state.messages = [
            {"role": "assistant", "content": INITIAL_GREETING.strip()}
        ]
        st.rerun() # Rerun the app to clear the chat display

    st.markdown("---")
    st.warning(
        "**Emergency Contact:**\nIf you are experiencing a critical incident (P1), "
        "please contact the IT Helpdesk directly at extension **123**."
    )
    st.markdown("---")
    st.caption("Made with 💡 by the IT Team")

# --- UI Elements ---
st.title("🤖 IT Helpdesk Assistant")
st.caption("Powered by the internal Knowledge Base of PT Solusi IT Konsultan (PT SITK)")

# --- Load RAG Pipeline ---
# Using st.cache_resource to load the pipeline once and store it in the cache.
# This prevents the pipeline from being reloaded with every user interaction.
@st.cache_resource
def load_pipeline():
    """Loads the RAG pipeline."""
    return build_rag_pipeline()

with st.spinner("Preparing the assistant, please wait... This may take a moment on the first load."):
    rag_pipeline = load_pipeline()

# --- Chat History ---
# Initialize chat history in session state if it doesn't exist
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": INITIAL_GREETING}
    ]

# Display messages from chat history every time the app reruns
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- User Input and Response ---
# Accept input from the user
if prompt := st.chat_input("Type your question here..."):
    # Add the user's message to history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display the assistant's response
    with st.chat_message("assistant"):
        with st.spinner("Searching for an answer in the Knowledge Base..."):
            # Run the pipeline with the user's query
            response = rag_pipeline.invoke({"query": prompt})
            answer = response.get("result", "Sorry, I couldn't find an answer at this time.")
            source_documents = response.get("source_documents", [])

            st.markdown(answer)

            # Display source documents in an expander
            if source_documents:
                with st.expander("View Answer Sources"):
                    for i, doc in enumerate(source_documents):
                        st.markdown(f"**Source {i+1}**")
                        st.code(doc.page_content, language="text")

            # Add the assistant's response to history
            st.session_state.messages.append({"role": "assistant", "content": answer})
