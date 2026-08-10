import os
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

def query_rag():
    db_path = os.path.join("data", "vectorstore", "db_faiss")
    
    # Aapki working Gemini API Key
    api_key = "YOUR_GEMINI_API_KEY"
    
    # 1. Embeddings Model load karein (Must be same as used in database.py)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", 
        google_api_key=api_key
    )
    
    # 2. FAISS Database load karein
    if not os.path.exists(db_path):
        print(f"[ERROR] FAISS Database is path par nahi mila: {db_path}")
        return
        
    print("FAISS Database load ho raha hai...")
    # Windows par pickle file read karne ke liye allow_dangerous_deserialization=True zaroori hai
    db = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
    
    # 3. Gemini LLM load karein (Using stable gemini-3.5-flash)
    llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=api_key,
    temperature=0.3
)
    
    # Interactive Q&A loop chalayein
    print("\n" + "="*50)
    print("Pakistan Legal RAG Assistant is Ready!")
    print("Type 'exit' or 'quit' to close.")
    print("="*50 + "\n")
    
    while True:
        user_query = input("Ask a question about the Constitution: ")
        if user_query.lower() in ['exit', 'quit']:
            print("Exiting...")
            break
            
        if not user_query.strip():
            continue
            
        print("\nDatabase search ho raha hai aur answer generate kiya ja raha hai...")
        try:
            # A. Database se similarity search ke zariye top 4 relevant paragraphs nikalay
            docs = db.similarity_search(user_query, k=4)
            
            # B. Un paragraphs ko ek single text block me combine kiya
            context_text = ""
            for doc in docs:
                context_text += doc.page_content + "\n\n"
                
            # C. Sawaal aur context ko prompt ki shakl me format kiya (UPDATED PROMPT FOR ARTICLES)
            system_prompt = (
                "You are an expert legal assistant specialized in the Constitution of Pakistan.\n"
                "Your task is to answer the user's question accurately based ONLY on the provided retrieved context.\n\n"
                "CRITICAL INSTRUCTIONS:\n"
                "1. You MUST explicitly mention the specific Article number, Section, or Part of the Constitution in the text of your answer (for example, state 'According to Article 9A of the Constitution...' or 'Article 25A states that...').\n"
                "2. Do not generalize. If the context contains the Article number, it is mandatory to include it in your final written response.\n"
                "3. If the answer is not mentioned in the context, say strictly 'I cannot find the answer in the provided documents.' Do not make up facts or hallucinate.\n\n"
                f"Retrieved Context:\n{context_text}\n"
                f"User Question: {user_query}\n\n"
                "Answer:"
            )
            
            # D. Stable LLM call (invoke is 100% stable on VPN networks)
            response = llm.invoke(system_prompt)
            content = response.content
            
            print("\n--- ANSWER ---")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and 'text' in part:
                        print(part['text'], end="")
                    elif isinstance(part, str):
                        print(part, end="")
            elif isinstance(content, str):
                print(content, end="")
            print("\n")
            
            print("--- SOURCE CITATIONS ---")
            sources = []
            for doc in docs:
                source_file = doc.metadata.get("source", "Unknown")
                # Path se sirf file ka naam nikalne ke liye split kiya
                file_name = os.path.basename(source_file)
                page_num = doc.metadata.get("page", 0) + 1
                sources.append(f"- {file_name} (Page {page_num})")
            
            # Duplicate sources ko mita kar print karne ke liye
            for src in set(sources):
                print(src)
            print("="*50 + "\n")
            
        except Exception as e:
            print(f"Error querying RAG: {e}\n")

if __name__ == "__main__":
    query_rag()