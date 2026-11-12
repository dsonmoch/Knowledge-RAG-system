import os
from dataclasses import dataclass
import pymupdf

@dataclass
class DocumentChunk:
    chunk_id: str
    doc_name: str
    content: str
    metadata: dict = None

def load_and_chunk_pdf(file_path: str, chunk_size: int = 500, chunk_overlap: int = 50):
    """"Loads a PDF file and splits it into structured chunks while preserving headings."""

    file_path = os.path.abspath(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    doc_name = os.path.basename(file_path)
    doc = pymupdf.open(file_path)
    structured_chunks = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]
        for b in (blocks):
            if b.get("type") == 0:
                for l in b.get("lines", []):
                    for s in l.get("spans", []):
                        text = s.get("text", "").strip()
                        structured_chunks.append(
                            DocumentChunk(
                                chunk_id=f"{doc_name}_page_{page_num + 1}",
                                doc_name=doc_name,
                                content=text,
                                metadata={"page_number": page_num + 1}
                            )
                        )
                        if text:
                            print(f"Page {page_num + 1}: {text}")
    return structured_chunks


if __name__ == "__main__":
    test_file = os.path.join("data", "raw_file", "October Magazine 2026.pdf")
    chunks = load_and_chunk_pdf(test_file)
    print(f"{chunks}")





