import os
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# Windows download freeze settings
os.environ["HF_HUB_DISABLE_XET"] = "1"

# Aapki working Gemini API Key aur FAISS path
API_KEY = "YOUR_GEMINI_API_KEY"
DB_PATH = os.path.join("data", "vectorstore", "db_faiss")

# Page config
st.set_page_config(page_title="Pakistan Legal AI Assistant", page_icon="⚖️", layout="wide")

# Sidebar UI
st.sidebar.image("https://img.icons8.com/color/96/scale.png", width=80)
st.sidebar.title("⚖️ Legal Services Panel")
st.sidebar.markdown("---")

# Service A: Urdu Translation Toggle
st.sidebar.subheader("🌐 Language Service")
translate_to_urdu = st.sidebar.checkbox("Translate / Explain in Simple Urdu", value=False)

# Service B: Guidelines
st.sidebar.subheader("📋 Assistant Guidelines")
st.sidebar.info(
    "1. Auto-Memory active (Understands follow-up questions).\n"
    "2. Auto-Language alignment (Roman Urdu questions get Roman Urdu answers).\n"
    "3. Excludes Table of Contents noise completely."
)

st.sidebar.markdown("---")
st.sidebar.write("⚡ Enterprise RAG Engine Active")

# Main Header
st.title("⚖️ Pakistan Legal Assistant (RAG)")
st.write("Ask any question about the Constitution of Pakistan (Updated up to the 27th Amendment, 2025).")

# Chat history initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

# Load system
@st.cache_resource
def load_rag_system():
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", 
        google_api_key=API_KEY
    )
    db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        google_api_key=API_KEY,
        temperature=0.3
    )
    return db, llm

try:
    db, llm = load_rag_system()
except Exception as e:
    st.error(f"Error loading system: {e}")
    st.stop()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle User Input
if user_query := st.chat_input("Ask a question about the Constitution..."):
    # Save user message to history
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            try:
                # 1. CONVERSATIONAL MEMORY (Query Condensation with Clean Parser)
                search_query = user_query
                if len(st.session_state.messages) > 1:
                    history_summary = ""
                    for msg in st.session_state.messages[-5:-1]:
                        role_name = "User" if msg["role"] == "user" else "Assistant"
                        clean_content = msg["content"].split("**Source Citations:**")[0].strip()
                        history_summary += f"{role_name}: {clean_content}\n"
                    
                    condensation_prompt = (
                        "Given the following chat history and a follow-up question, rewrite the follow-up question "
                        "to be a standalone search query about the Constitution of Pakistan.\n"
                        "Do not answer the question, just rewrite it.\n\n"
                        f"Chat History:\n{history_summary}\n"
                        f"Follow-up Question: {user_query}\n\n"
                        "Standalone search query (Output ONLY the rewritten query, nothing else):"
                    )
                    
                    condensed_response = llm.invoke(condensation_prompt)
                    condensed_content = condensed_response.content
                    
                    # Condensed output clean block to string logic
                    condensed_text = ""
                    if isinstance(condensed_content, list):
                        for part in condensed_content:
                            if isinstance(part, dict) and 'text' in part:
                                condensed_text += part['text']
                            elif isinstance(part, str):
                                condensed_text += part
                    elif isinstance(condensed_content, str):
                        condensed_text = condensed_content
                        
                    search_query = condensed_text.strip()

                # 2. Database search
                docs = db.similarity_search(search_query, k=4)
                
                # Context combine
                context_text = ""
                for doc in docs:
                    context_text += doc.page_content + "\n\n"
                
                # Auto-Urdu Instruction
                urdu_instruction = ""
                if translate_to_urdu:
                    urdu_instruction = "You must translate and explain the final answer in clear and simple Urdu (or Roman Urdu)."
                
                # 3. System Prompt
                system_prompt = (
                    "You are an expert legal assistant specialized in the Constitution of Pakistan.\n"
                    "Your task is to answer the user's question accurately based ONLY on the provided retrieved context.\n\n"
                    "CRITICAL INSTRUCTIONS:\n"
                    "1. You MUST explicitly mention the specific Article number, Section, or Part of the Constitution in the text of your answer (for example, state 'According to Article 9A of the Constitution...' or 'Article 25A states that...').\n"
                    "2. Do not generalize. If the context contains the Article number, it is mandatory to include it in your final written response.\n"
                    "3. Language Alignment: If the user asks a question in Roman Urdu (using English alphabets but Urdu words like 'kon', 'kab', 'kis', 'bn sakta', 'kya', 'hai'), you MUST reply in clear Roman Urdu (using English alphabets but Urdu words). If the user asks in English, reply in English.\n"
                    "4. If the answer is not mentioned in the context, say strictly 'I cannot find the answer in the provided documents.' Do not make up facts or hallucinate.\n"
                    f"5. {urdu_instruction}\n\n"
                    f"Retrieved Context:\n{context_text}\n"
                    f"User Question: {user_query}\n\n"
                    "Answer:"
                )
                
                # LLM Call
                response = llm.invoke(system_prompt)
                content = response.content
                
                # Parse block-based JSON to pure text
                answer_text = ""
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and 'text' in part:
                            answer_text += part['text']
                        elif isinstance(part, str):
                            answer_text += part
                elif isinstance(content, str):
                    answer_text = content
                
                # Citations
                sources = []
                for doc in docs:
                    source_file = doc.metadata.get("source", "Unknown")
                    file_name = os.path.basename(source_file)
                    page_num = doc.metadata.get("page", 0) + 1
                    sources.append(f"- {file_name} (Page {page_num})")
                
                unique_sources = "\n".join(list(set(sources)))
                full_response = f"{answer_text}\n\n**Source Citations:**\n{unique_sources}"
                
                st.markdown(full_response)
                
                # Export draft button
                st.download_button(
                    label="📥 Download Legal Draft (.txt)",
                    data=full_response,
                    file_name="legal_draft.txt",
                    mime="text/plain"
                )
                
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                
            except Exception as e:
                st.error(f"Error generating answer: {e}")