import streamlit as st
# Import the function from clg_agent instead of the raw executor variable
from col_agent import initialize_agent_system

st.set_page_config(page_title="College AI Assistant", page_icon="🎓", layout="centered")
st.title("🎓 Local College AI Assistant")

# --- THE SPEED FIX: Cache the backend resource ---
@st.cache_resource
def load_cached_agent():
    return initialize_agent_system()

# This takes a moment only on the very first page load; after that, it's instant!
agent_executor = load_cached_agent()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User prompt execution box
if user_query := st.chat_input("Type your academic request here..."):
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    with st.chat_message("assistant"):
        with st.spinner("Calculating..."):
            try:
                response = agent_executor.invoke({"input": user_query})
                output_text = response["output"]
                st.markdown(output_text)
                st.session_state.messages.append({"role": "assistant", "content": output_text})
            except Exception as e:
                st.error(f"An error occurred: {e}")