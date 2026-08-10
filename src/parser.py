import os
import re
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

def load_and_preprocess_pdf(pdf_path):
    """
    PDF file ko load karta hai aur basic clean-up karta hai.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file nahi mili: {pdf_path}")
        
    print(f"Loading PDF: {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    return pages

def structure_aware_legal_chunking(pages):
    """
    Legal document ko Article-by-Article split karta hai using Regex.
    Har chunk ko uske Article number se tag (metadata) karta hai.
    """
    print("\n[INFO] Structure-Aware Legal Chunking active ho rahi hai...")
    
    # Saare pages ka text combine kiya
    full_text = ""
    for page in pages:
        full_text += page.page_content + "\n"
        
    # Basic clean-up (extra whitespace mita di)
    full_text = re.sub(r' +', ' ', full_text)
    
    # [OCR FOOTNOTE GLITCH FIX] Footnote superscript '1' aur Article '1' ke join hone ka glitch automatically fix kiya
    full_text = full_text.replace("\n11. (1) Pakistan", "\n1. (1) Pakistan")
    
    # Regex Pattern: Yeh pattern check karta hai naye line par "Number." ya "NumberA." (jaise 19. ya 25A.)
    # Aur uske baad space aur capital letter se shuru hone wali surkhi ko detect karta hai.
    article_split_pattern = r'\n(\d+[A-Z]?)\.\s+'
    
    # Split text by articles
    parts = re.split(article_split_pattern, full_text)
    
    chunks = []
    
    # Pehla part usually title ya preamble hota hai jo Article 1 se pehle aata hai
    if parts[0].strip():
        chunks.append(Document(
            page_content=parts[0].strip(),
            metadata={"source": "constitution.pdf", "article_number": "Preamble/Intro"}
        ))
        
    # Sliced parts loop: parts[1] hoga Article Number, parts[2] hoga uska text content
    for idx in range(1, len(parts), 2):
        article_num = parts[idx]
        article_content = parts[idx+1].strip() if idx+1 < len(parts) else ""
        
        if article_content:
            # Reconstruct the full text block of the article
            full_article_text = f"Article {article_num}. {article_content}"
            
            # Metadata tag: Article number isme specifically save kar diya
            metadata = {
                "source": "constitution.pdf",
                "article_number": article_num
            }
            
            chunks.append(Document(page_content=full_article_text, metadata=metadata))
            
    print(f"[SUCCESS] Legal structure ke tehat {len(chunks)} Articles/Chunks banaye gaye hain.")
    return chunks

if __name__ == "__main__":
    # Test path setting
    RAW_PDF_PATH = os.path.join("data", "raw", "constitution.pdf")
    try:
        pages = load_and_preprocess_pdf(RAW_PDF_PATH)
        # Slicing Table of Contents pages
        pages_content = pages[22:] if len(pages) > 22 else pages
        chunks = structure_aware_legal_chunking(pages_content)
        if chunks:
            print("\n--- Advanced Chunk Sample (Article 1) ---")
            print(f"Article Tag: {chunks[1].metadata.get('article_number')}")
            print(f"Content:\n{chunks[1].page_content[:300]}...")
    except Exception as e:
        print(f"Error: {e}")