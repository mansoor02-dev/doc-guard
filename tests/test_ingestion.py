from io import BytesIO
from unittest.mock import Mock

import pytest
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.ingestion import ParsedPage, chunk, embed, parse
from app.ingestion import pipeline


def _make_text_pdf() -> bytes:
    from pypdf import PdfWriter

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 72 200 Td (Hello PDF) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)

    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_parse_pdf_keeps_one_based_page_number() -> None:
    pages = parse("document.pdf", _make_text_pdf())

    assert pages == [ParsedPage("Hello PDF", 1)]


@pytest.mark.parametrize("file_name", ["notes.md", "notes.txt"])
def test_parse_text_decodes_utf8(file_name: str) -> None:
    pages = parse(file_name, "Café".encode("utf-8"))

    assert pages == [ParsedPage("Café", 1)]


def test_parse_preserves_markdown_table_text() -> None:
    table = "| Record | Days |\n| --- | --- |\n| Audit logs | 90 |"

    assert parse("retention.md", table.encode()) == [ParsedPage(table, 1)]


@pytest.mark.parametrize(
    ("file_name", "content"),
    [
        ("empty.pdf", b""),
        ("empty.txt", b""),
        ("blank.md", b" \n\t"),
    ],
)
def test_parse_rejects_empty_documents(file_name: str, content: bytes) -> None:
    with pytest.raises(ValueError, match="contains no text"):
        parse(file_name, content)


def test_parse_rejects_unsupported_extensions() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse("document.docx", b"text")


def test_chunk_splits_pages_independently_and_preserves_page_numbers() -> None:
    chunks = chunk(
        [
            ParsedPage("first page text", 2),
            ParsedPage("second page text", 5),
        ],
        chunk_size=12,
        chunk_overlap=0,
    )

    assert len(chunks) > 2
    assert [item.page_number for item in chunks] == [2, 2, 5, 5]
    assert all(len(item.text) <= 12 for item in chunks)


def test_embed_requests_normalized_sentence_transformer_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Mock()
    model.encode.return_value.tolist.return_value = [[0.6, 0.8]]
    monkeypatch.setattr(pipeline, "_load_embedding_model", lambda: model)

    assert embed(["sample text"]) == [[0.6, 0.8]]
    model.encode.assert_called_once_with(
        ["sample text"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
