import os
from dataclasses import dataclass
import pymupdf
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

@dataclass
class DocumentChunk:
    chunk_id: str
    doc_name: str
    content: str

def extract_text(doc: pymupdf.Document) -> str:
    text_parts = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]
        
        for b in (blocks):
            if b.get("type") == 0:
                for l in b.get("lines", []):
                    for s in l.get("spans", []):
                        span_text = s.get('text', '').strip()
                        text_parts.append(span_text)
    text = " ".join(text_parts)
    return text

def load_and_chunk_pdf(chunk_size: int = 1200, chunk_overlap: int = 150):
    """"Loads a PDF file and splits it into structured chunks while preserving headings."""
    folder_path = Path("data/raw_file")
    if not folder_path:
        raise FileNotFoundError("Folder not found.")
    files = [f.name for f in folder_path.iterdir() if f.is_file()]
    structured_chunks = []
    for f in files:
        pdf_path = os.path.join("data","raw_file",f)
        file_path = os.path.abspath(pdf_path)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        doc_name = os.path.basename(file_path)
        doc = pymupdf.open(file_path)
        
        doc_text = extract_text(doc=doc)
        splitter = RecursiveCharacterTextSplitter(
                chunk_size = chunk_size,
                chunk_overlap = chunk_overlap,
                separators = ["\n\n", "\n", ". ", " ", ""],
                is_separator_regex=False
            )

        raw_chunks = splitter.split_text(doc_text)
        for idx, chunk_text in enumerate(raw_chunks):
            text = chunk_text.page_content if hasattr(chunk_text, "page_content") else str(chunk_text)
            if not text.strip():
                continue
            structured_chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_name}_chunk_{idx}",
                    doc_name=doc_name,
                    content=text,
                )
            )
    return structured_chunks


if __name__ == "__main__":
    test_file = os.path.join("data", "raw_file", "October Magazine 2026.pdf")
    chunks = load_and_chunk_pdf(test_file)
    # print(f"{chunks}")





