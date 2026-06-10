import requests
import streamlit as st


API_BASE_URL = "http://localhost:8000"


st.set_page_config(page_title="Intelligent Search Engine", layout="wide")
st.title("Intelligent Search Engine")

with st.sidebar:
    st.header("Upload")
    uploaded_file = st.file_uploader("Choose a document", type=["pdf", "txt", "md"])
    if uploaded_file and st.button("Upload"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        response = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=10)
        if response.ok:
            st.success(response.json()["message"])
        else:
            st.error("Upload failed.")

st.header("Search")
query = st.text_input("Ask a question")

if st.button("Search", type="primary") and query.strip():
    response = requests.post(f"{API_BASE_URL}/search", json={"query": query}, timeout=10)
    if response.ok:
        data = response.json()
        st.subheader("Answer")
        st.write(data["answer"])

        st.subheader("Routing")
        st.json(data["routing"])

        st.subheader("Agent Results")
        st.json(data["agent_results"])
    else:
        st.error("Search failed.")
