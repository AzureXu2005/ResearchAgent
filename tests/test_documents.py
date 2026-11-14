import re

import pymupdf
import pytest

from research_agent.documents import Page, chunk_pages, extract_document


def test_pdf_extracts_text_and_preserves_page_number():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Introduction: an ECG research study.")
        pdf.new_page().insert_text((72, 72), "Results: sensitivity was evaluated.")
        data = pdf.tobytes()
    pages = extract_document(data, "study.pdf")
    assert [page.number for page in pages] == [1, 2]
    assert "ECG" in pages[0].text
    assert "sensitivity" in pages[1].text


def test_scanned_pdf_fails_with_ocr_guidance():
    with pymupdf.open() as pdf:
        pdf.new_page()
        data = pdf.tobytes()
    with pytest.raises(ValueError, match="OCR"):
        extract_document(data, "scan.pdf")


def test_mixed_pdf_reports_missing_page_text():
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Readable page.")
        data = pdf.tobytes()
    pages = extract_document(data, "mixed.pdf")
    assert pages[0].warning
    assert pages[1].number == 2


@pytest.mark.parametrize(
    "data,name", [(b"bad", "x.pdf"), (b"\x00abc", "x.txt"), (b"test", "x.exe"), (b"\xff", "x.txt")]
)
def test_malformed_documents_fail(data, name):
    with pytest.raises(ValueError):
        extract_document(data, name)


def test_chunking_long_multilingual_text_has_no_missing_symbols():
    text = "# Methods\n\n" + "".join(f"研究{i:04d}。" for i in range(1000))
    chunks = chunk_pages([Page(text, 7)], max_chars=200, overlap=30)
    assert all(0 < len(chunk.text) <= 200 and chunk.page == 7 for chunk in chunks)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    combined = "".join(chunk.text for chunk in chunks)
    # Every unique source character span is present in at least one overlapping chunk.
    for token in re.findall(r"研究\d+。", text):
        assert token in combined
    assert chunks[-1].section == "Methods"


def test_chunking_keeps_page_boundaries_and_paragraphs():
    para = "A " * 65
    chunks = chunk_pages(
        [Page(para + "\n\n" + para, 1), Page("Conclusion", 2)], max_chars=200, overlap=20
    )
    assert chunks[0].text == para.strip()
    assert chunks[-1].text == "Conclusion"
    assert chunks[-1].page == 2


@pytest.mark.parametrize("size,overlap", [(99, 1), (200, 100), (200, -1)])
def test_invalid_chunk_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([Page("abc", 1)], max_chars=size, overlap=overlap)
