import os
import time  # Rate limit ke liye pause lene ke liye

# Windows download freeze ko solve karne ke liye setting
os.environ["HF_HUB_DISABLE_XET"] = "1"

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# src/parser.py se functions import kiye ja rahe hain
from parser import load_and_preprocess_pdf, structure_aware_legal_chunking

def create_vector_db():
    raw_pdf_path = os.path.join("data", "raw", "constitution.pdf")
    vectorstore_dir = os.path.join("data", "vectorstore")
    db_path = os.path.join(vectorstore_dir, "db_faiss")
    
    # Aapki working Gemini API Key
    api_key = "YOUR_GEMINI_API_KEY"
    
    if api_key == "YOUR_GEMINI_API_KEY_HERE" or not api_key:
        print("\n[ERROR] Meherbani karke Gemini API Key paste karein!")
        return

    # 1. PDF load aur preprocessing
    pages = load_and_preprocess_pdf(raw_pdf_path)
    
    # [TOC NOISE FILTER] Pehle 22 Index / Contents pages ko database se bahar nikala
    if len(pages) > 22:
        print("\n[INFO] Filter lagaya ja raha hai: Pehle 22 Index (Table of Contents) pages ko database se bahar nikal diya gaya hai...")
        pages = pages[22:]
        
    # 2. Structure-Aware Legal Chunks banayein (Omit old character chunker)
    chunks = structure_aware_legal_chunking(pages)
    
    if not chunks:
        print("Embedding banane ke liye koi chunks nahi mile.")
        return
        
    print("\n[INFO] Gemini API ke zariye online Embeddings generate ho rahi hain...")
    
    # 3. Stable Gemini Embeddings (Yahan par aapki Gemini API Key use ho rahi hai!)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", 
        google_api_key=api_key
    )
    
    print("\n[INFO] FAISS database build ho raha hai...")
    
    # 4. Smart Batching + Crash Proof Loop (Bina crash hue poora kaam karega)
    batch_size = 12
    db = None
    total_chunks = len(chunks)
    
    i = 0
    while i < total_chunks:
        batch = chunks[i : i + batch_size]
        current_batch_num = (i // batch_size) + 1
        total_batches = (total_chunks - 1) // batch_size + 1
        
        print(f"\nProcessing Batch {current_batch_num} of {total_batches} ({len(batch)} chunks)...")
        
        try:
            # Is chote batch ka database banaya
            batch_db = FAISS.from_documents(batch, embeddings)
            
            # Is batch ko main database me merge kar diya
            if db is None:
                db = batch_db
            else:
                db.merge_from(batch_db)
            
            # Agar batch successfully ban gaya, to agle batch par chalein
            i += batch_size
            
            # Har successful batch ke baad 10 seconds ka normal pause
            if i < total_chunks:
                print("[WAIT] Rate limit se bachne ke liye 10 seconds ka pause...")
                time.sleep(10)
                
        except Exception as e:
            # Agar koi bhi error aaye (Internet Drop, 10054, ya Rate Limit)
            print(f"\n[TEMPORARY ERROR] Spacing/Network error aaya: {e}")
            print("[WAIT] 15 seconds ka sabr kar rahe hain, phir khud hi automatically is batch ko dobara try karenge...")
            time.sleep(15)
            
    # 5. Final Database ko save karein
    if not os.path.exists(vectorstore_dir):
        os.makedirs(vectorstore_dir)
        
    db.save_local(db_path)
    print(f"\n[SUCCESS] MUBARAK HO! FAISS Database kamyabi se bina crash hue save ho gaya hai: {db_path}")

if __name__ == "__main__":
    create_vector_db()