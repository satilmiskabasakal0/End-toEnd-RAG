import io
from pypdf import PdfReader

def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extracts raw text from a Streamlit UploadedFile object.
    
    Args:
        uploaded_file: The PDF file object from Streamlit.
        
    Returns:
        str: The full text content of the PDF.
    """
    try:
        reader = PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return ""

def create_chunks(text: str, chunk_size: int = 1000, overlap: int = 100) -> list[str]:
    """
    Splits a long string into smaller chunks with overlap.
    
    Args:
        text (str): The input text.
        chunk_size (int): The maximum size of each chunk.
        overlap (int): Number of characters to overlap between chunks (preserves context).
        
    Returns:
        list[str]: A list of text chunks.
    """
    if not text:
        return []
        
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunks.append(text[start:end])
        # Move forward by chunk_size minus the overlap
        start += (chunk_size - overlap)
        
    return chunks