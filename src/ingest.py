import os
import pymupdf
import re
import hashlib
from pymupdf import Document
from dataclasses import dataclass
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_name: str
    content: str
    page_number: int
    section: str

def make_chunk_id(doc_name: str, page_number: int, index: int, content: str) -> str:
    """Generates a deterministic, unique ID so re-running ingestion skips already-embedded chunks."""
    digest = hashlib.sha256(f"{doc_name}:{page_number}:{index}:{content}".encode("utf-8")).hexdigest()[:16]
    return f"{doc_name}_p{page_number}_{index}_{digest}"

def clean_markdown(text: str) -> str:
    text = re.sub(
        r"<!--\s*Start of picture text\s*-->.*?(?:<!--\s*End of picture text\s*-->|$)",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"</?(?:u|mark|span|b|i|em|strong|font)[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^.*✫.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\*\*Youtube:\*\*.*$", "", text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r"^(#{1,6})\s*\*\*(.+?)\*\*\s*$", r"\1 \2", text, flags=re.MULTILINE)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def extract_text(doc: Document) -> list[tuple[str, dict]]:
    pages = doc.to_markdown(page_chunks =True, use_ocr=False)
    sections = []
    doc_name = None
    current_section = None
    for page_dict in pages:
        metadata = page_dict["metadata"]
        raw_path = metadata.get("file_path") or doc._name or ""
        doc_name = os.path.basename(raw_path) if raw_path else None
        page_num = metadata.get("page_number") or (metadata.get("page", 0) + 1)
        md_text = clean_markdown(page_dict["text"])
        buffer = []

        for line in md_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                content = "\n".join(buffer).strip()
                if content:
                    sections.append((content, {
                            "page_number": page_num[0] if isinstance(page_num, tuple) else page_num,
                            "section": current_section,
                            "doc_name": doc_name 
                    }))
                buffer = []
                current_section = stripped.lstrip("#").lstrip("*").lstrip("<mark>").strip()
            buffer.append(line)
        content = "\n".join(buffer).strip()
        if content:
            sections.append((content,{
                "page_number": page_num,
                "section": current_section,
                "doc_name": doc_name 
            }))
    return sections

def load_and_chunk_pdf(chunk_size: int = 1200, chunk_overlap: int = 150):
    """"Loads a PDF file and splits it into structured chunks while preserving headings."""
    folder_path = Path("data/raw_file")
    if not folder_path:
        raise FileNotFoundError("Folder not found.")
    files = [f.name for f in folder_path.iterdir() if f.is_file()]
    structured_chunks = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        separators = ["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False
    )
            
    structured_chunks = []
    for f in files:
        pdf_path = os.path.join("data","raw_file",f)
        file_path = os.path.abspath(pdf_path)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        doc = pymupdf.open(file_path)
        extracted_text = extract_text(doc=doc)
        texts = [text for text, _ in extracted_text]
        metadatas = [{**meta} for _, meta in extracted_text]

        chunks = splitter.create_documents(texts=texts, metadatas=metadatas)
        for idx, chunk in enumerate(chunks):
            page_num= int(chunk.metadata.get("page_number", 1))
            section = chunk.metadata.get("section") or "General"
            doc_name = chunk.metadata.get("doc_name") or "None"
            content = chunk.page_content
            structured_chunks.append(
                DocumentChunk(
                    chunk_id= make_chunk_id(doc_name, page_num, idx, content),
                    doc_name = doc_name,
                    section = section,
                    page_number=page_num,
                    content=content
                )
            )
    return structured_chunks


if __name__ == "__main__":
    chunks = load_and_chunk_pdf()
    for chunk in chunks:

        print("*"*60)
        print(f"Chunk: {chunk}")





