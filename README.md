# Pakistan Legal RAG Assistant

An advanced, conversational Retrieval-Augmented Generation (RAG) assistant grounded in the Constitution of the Islamic Republic of Pakistan (updated up to the Twenty-Seventh Amendment, November 2025).

## Key Technical Features

*   **Structure-Aware Legal Chunking:** Instead of splitting the document by arbitrary character counts, a custom regular expression-based parser splits the document strictly on Article boundaries (e.g., Article 9A, 175E). This preserves legal document cohesiveness and prevents clauses from being sliced in half.
*   **Table of Contents (TOC) Noise Filtering:** Standard search often retrieves Table of Contents headings instead of actual clauses. Programmatic pre-processing automatically excludes index pages, ensuring direct targeting of core legal clauses.
*   **Conversational Memory (Query Condensation):** Resolves vague follow-up questions (e.g. "Explain its original jurisdiction") by summarizing the active chat history and rewriting the follow-up query into a standalone search term before querying the vector store.
*   **Bilingual Side-by-Side Interface:** Structured columns dynamically render the official English legal text on one side and a simplified, highly accurate explanation in Roman Urdu on the other.
*   **Resilience Engineering:** Integrated auto-retry, exponential back-off, and strict batching (batch size 12) to handle temporary network disconnects (WinError 10054) and Gemini free tier rate limits (429) during vector database compilation.

## Tech Stack

*   **Frontend:** Streamlit
*   **RAG Engine:** LangChain, FAISS (Local Vector Database)
*   **LLM & Embeddings:** Google Gemini API (`gemini-embedding-001` and `gemini-3.1-flash-lite`)

## Local Setup & Execution

### 1. Prerequisite Setup
Clone the repository and set up a Python virtual environment:
```bash
python -m venv venv
venv\Scripts\activate
Install the required dependencies:
code
Bash
pip install langchain langchain-community langchain-text-splitters pypdf sentence-transformers faiss-cpu streamlit google-generativeai python-dotenv langchain-google-genai cryptography rank-bm25 flashrank
2. Configure API Key
Open src/database.py and src/app.py and paste your Gemini API Key in the designated variable.
3. Build Vector Database
Ensure your PDF of the Constitution is placed at data/raw/constitution.pdf and run:
code
Bash
python src/database.py
4. Run Web Application
Run the Streamlit application to start querying the legal chatbot:
code
Bash
streamlit run src/app.py
Legal Disclaimer
This application is designed for educational and informational purposes only. It is not a substitute for professional legal advice. Users are advised to consult a qualified lawyer for active legal cases.
