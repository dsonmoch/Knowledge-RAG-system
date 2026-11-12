import pymupdf

from src.ingest import load_and_chunk_pdf


def test_load_and_chunk_pdf_assigns_unique_ids_to_spans(tmp_path):
    pdf_path = tmp_path / "multiple-spans.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "First span")
    page.insert_text((72, 100), "Second span")
    document.save(pdf_path)
    document.close()

    chunks = load_and_chunk_pdf(str(pdf_path))

    assert len(chunks) == 2
    assert len({chunk.chunk_id for chunk in chunks}) == 2
