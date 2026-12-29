import io
import os
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

import pytest
from bs4 import BeautifulSoup as RealBeautifulSoup
from docx import Document
from ebooklib import epub
from pypdf import PdfWriter

from app import extractors
from app.extractors import extract_text_from_upload


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def _build_zip_bytes(entries: List[Tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries:
            zf.writestr(name, content)
    return buf.getvalue()


def _spoof_zip_uncompressed_sizes(raw_bytes: bytes, spoofed_size: int) -> bytes:
    """Rewrites uncompressed size in both CDFH (+24) and LFH (+22) to simulate a spoofed header."""
    buf = bytearray(raw_bytes)
    eocd_offset = buf.rfind(b"PK\x05\x06")
    assert eocd_offset != -1, "End-of-central-directory signature not found."

    total_entries = struct.unpack_from("<H", buf, eocd_offset + 10)[0]
    cd_offset = struct.unpack_from("<I", buf, eocd_offset + 16)[0]

    pos = cd_offset
    for _ in range(total_entries):
        assert buf[pos : pos + 4] == b"PK\x01\x02", "Invalid CDFH signature."
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", buf, pos + 28)
        lfh_offset = struct.unpack_from("<I", buf, pos + 42)[0]

        struct.pack_into("<I", buf, pos + 24, spoofed_size)
        assert buf[lfh_offset : lfh_offset + 4] == b"PK\x03\x04", "Invalid LFH signature."
        struct.pack_into("<I", buf, lfh_offset + 22, spoofed_size)

        pos += 46 + name_len + extra_len + comment_len

    return bytes(buf)


def _set_zip_encrypted_flag(raw_bytes: bytes) -> bytes:
    """Sets general-purpose bit 0 (encrypted flag) in both CDFH (+8) and LFH (+6)."""
    buf = bytearray(raw_bytes)
    eocd_offset = buf.rfind(b"PK\x05\x06")
    assert eocd_offset != -1, "End-of-central-directory signature not found."

    total_entries = struct.unpack_from("<H", buf, eocd_offset + 10)[0]
    cd_offset = struct.unpack_from("<I", buf, eocd_offset + 16)[0]

    pos = cd_offset
    for _ in range(total_entries):
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", buf, pos + 28)
        lfh_offset = struct.unpack_from("<I", buf, pos + 42)[0]

        cd_flags = struct.unpack_from("<H", buf, pos + 8)[0]
        lf_flags = struct.unpack_from("<H", buf, lfh_offset + 6)[0]
        struct.pack_into("<H", buf, pos + 8, cd_flags | 0x1)
        struct.pack_into("<H", buf, lfh_offset + 6, lf_flags | 0x1)

        pos += 46 + name_len + extra_len + comment_len

    return bytes(buf)


def _build_blank_pdf_bytes(page_count: int) -> bytes:
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_docx_bytes(paragraphs: List[str]) -> bytes:
    doc = Document()
    for text in paragraphs:
        doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _build_epub_bytes(chapters: List[Tuple[str, str]]) -> bytes:
    book = epub.EpubBook()
    book.set_identifier("test-book-id")
    book.set_title("Test Book")
    book.set_language("en")

    items = []
    for filename, body in chapters:
        item = epub.EpubHtml(title=filename, file_name=filename, lang="en")
        item.content = f"<html><body><p>{body}</p></body></html>".encode("utf-8")
        book.add_item(item)
        items.append(item)

    book.toc = tuple(items)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *items]

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as tmp:
            tmp_path = tmp.name
        epub.write_epub(tmp_path, book)
        return Path(tmp_path).read_bytes()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# ---------------------------------------------------------------------------
# 1. Oversized / malformed ZIP archive guards (EPUB & DOCX)
# ---------------------------------------------------------------------------

def test_archive_too_many_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_ENTRIES", 3)
    raw = _build_zip_bytes([(f"file_{i}.xml", b"ok") for i in range(4)])

    with pytest.raises(ValueError, match=r"too many files"):
        extract_text_from_upload("many.epub", raw)


def test_archive_password_protected_rejected() -> None:
    raw = _set_zip_encrypted_flag(_build_zip_bytes([("chapter.xhtml", b"secret")]))

    with pytest.raises(ValueError, match=r"Password-protected"):
        extract_text_from_upload("locked.docx", raw)


@pytest.mark.parametrize("filename", ["big.epub", "big.docx"])
def test_archive_declared_single_entry_limit(
    monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_ENTRY_BYTES", 1024)
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", 10_000)
    raw = _build_zip_bytes([("chapter.xhtml", b"A" * 2048)])

    with pytest.raises(ValueError, match=r"larger than"):
        extract_text_from_upload(filename, raw)


def test_archive_declared_total_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_ENTRY_BYTES", 1024)
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", 1500)
    raw = _build_zip_bytes([("a.xml", b"A" * 900), ("b.xml", b"B" * 900)])

    with pytest.raises(ValueError, match=r"expands beyond"):
        extract_text_from_upload("total.epub", raw)


def test_archive_high_compression_ratio_blocked() -> None:
    # 2 MiB of 'A' compresses to ~2 KiB (> 100x ratio, above 1 MiB threshold)
    raw = _build_zip_bytes([("chapter.xhtml", b"A" * (2 * 1024 * 1024))])

    with pytest.raises(ValueError, match=r"compression ratio"):
        extract_text_from_upload("bomb.epub", raw)


def test_archive_tiny_high_ratio_entry_allowed() -> None:
    # 10 KiB of 'A' stays below RATIO_CHECK_MIN_BYTES (1 MiB) so boilerplate XML passes
    raw = _build_zip_bytes([("styles.xml", b"A" * (10 * 1024))])
    extractors._validate_zip_archive(raw, "EPUB")


@pytest.mark.parametrize("filename,label", [("bad.epub", "EPUB"), ("bad.docx", "DOCX")])
def test_archive_corrupt_bytes_rejected(filename: str, label: str) -> None:
    with pytest.raises(ValueError, match=rf"Could not read {label} archive"):
        extract_text_from_upload(filename, b"not-a-valid-zip-file")


# ---------------------------------------------------------------------------
# 2. Spoofed ZIP header sizes (CRC check + Stage-2 streaming validation)
# ---------------------------------------------------------------------------

def _fake_open_factory(payloads: dict[str, bytes]):
    """Simulates a stream yielding real inflated bytes despite a spoofed ZipInfo.file_size."""
    def _fake_open(self: zipfile.ZipFile, name, mode: str = "r", *args, **kwargs):
        key = name.filename if isinstance(name, zipfile.ZipInfo) else name
        return io.BytesIO(payloads[key])

    return _fake_open


@pytest.mark.parametrize("filename,label", [("spoofed.epub", "EPUB"), ("spoofed.docx", "DOCX")])
def test_binary_spoofed_zip_rejected_by_crc(filename: str, label: str) -> None:
    raw = _build_zip_bytes([("chapter.xhtml", b"A" * 4096)])
    spoofed = _spoof_zip_uncompressed_sizes(raw, spoofed_size=10)

    with zipfile.ZipFile(io.BytesIO(spoofed)) as zf:
        assert zf.infolist()[0].file_size == 10

    # Stdlib ZipExtFile stops at declared file_size and rejects the CRC-32 mismatch
    with pytest.raises(ValueError, match=rf"Could not read {label} archive: Bad CRC-32"):
        extract_text_from_upload(filename, spoofed)


@pytest.mark.parametrize("filename", ["spoofed.epub", "spoofed.docx"])
def test_stage2_spoofed_single_entry_size_blocked(
    monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_ENTRY_BYTES", 1024)
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", 10_000)

    payload = b"A" * 4096
    raw = _build_zip_bytes([("chapter.xhtml", payload)])
    spoofed = _spoof_zip_uncompressed_sizes(raw, spoofed_size=10)

    with zipfile.ZipFile(io.BytesIO(spoofed)) as zf:
        assert zf.infolist()[0].file_size == 10

    monkeypatch.setattr(zipfile.ZipFile, "open", _fake_open_factory({"chapter.xhtml": payload}))

    with pytest.raises(ValueError, match=r"larger than"):
        extract_text_from_upload(filename, spoofed)


def test_stage2_spoofed_total_size_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_ENTRY_BYTES", 1024)
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", 1500)

    payloads = {"a.xml": b"A" * 900, "b.xml": b"B" * 900}
    raw = _build_zip_bytes(list(payloads.items()))
    spoofed = _spoof_zip_uncompressed_sizes(raw, spoofed_size=10)

    with zipfile.ZipFile(io.BytesIO(spoofed)) as zf:
        assert sum(info.file_size for info in zf.infolist()) == 20

    monkeypatch.setattr(zipfile.ZipFile, "open", _fake_open_factory(payloads))

    with pytest.raises(ValueError, match=r"expands beyond"):
        extract_text_from_upload("spoofed_total.epub", spoofed)


def test_stage2_spoofed_compression_ratio_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_ENTRY_BYTES", 5 * 1024 * 1024)
    monkeypatch.setattr(extractors, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", 10 * 1024 * 1024)

    payload = b"A" * (2 * 1024 * 1024)
    raw = _build_zip_bytes([("chapter.xhtml", payload)])
    spoofed = _spoof_zip_uncompressed_sizes(raw, spoofed_size=10)

    monkeypatch.setattr(zipfile.ZipFile, "open", _fake_open_factory({"chapter.xhtml": payload}))

    with pytest.raises(ValueError, match=r"compression ratio"):
        extract_text_from_upload("spoofed_ratio.epub", spoofed)


# ---------------------------------------------------------------------------
# 3. PDF page-limit guards
# ---------------------------------------------------------------------------

def test_pdf_exceeds_page_limit_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractors, "MAX_PDF_PAGES", 3)
    pdf_bytes = _build_blank_pdf_bytes(4)

    with pytest.raises(ValueError, match=r"pages \(max"):
        extract_text_from_upload("too_long.pdf", pdf_bytes)


def test_pdf_page_limit_aborts_before_extract_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractors, "MAX_PDF_PAGES", 2)

    class _ExplodingPage:
        def extract_text(self) -> str:
            raise AssertionError("extract_text() must not run when page count exceeds limit")

    class _FakePdfReader:
        def __init__(self, _stream: io.BytesIO) -> None:
            self.pages = [_ExplodingPage(), _ExplodingPage(), _ExplodingPage()]

    monkeypatch.setattr(extractors, "PdfReader", _FakePdfReader)

    with pytest.raises(ValueError, match=r"pages \(max"):
        extract_text_from_upload("too_long.pdf", b"%PDF-fake")


def test_pdf_exact_page_limit_passes_page_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractors, "MAX_PDF_PAGES", 3)
    pdf_bytes = _build_blank_pdf_bytes(3)

    # Blank pages should pass page count check and fail later on empty text
    with pytest.raises(ValueError, match=r"No selectable text"):
        extract_text_from_upload("blank_three.pdf", pdf_bytes)


# ---------------------------------------------------------------------------
# 4. Early character cutoff guards (PDF, EPUB, DOCX)
# ---------------------------------------------------------------------------

def test_pdf_early_char_cutoff_stops_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractors, "MAX_EXTRACTED_CHARS", 50)
    calls = {"count": 0}

    class _Page:
        def __init__(self, text: str, fail_if_called: bool = False) -> None:
            self._text = text
            self._fail = fail_if_called

        def extract_text(self) -> str:
            calls["count"] += 1
            if self._fail:
                raise AssertionError("Page 3 should not be parsed after char limit is exceeded")
            return self._text

    class _FakePdfReader:
        def __init__(self, _stream: io.BytesIO) -> None:
            self.pages = [_Page("A" * 30), _Page("B" * 30), _Page("C" * 30, fail_if_called=True)]

    monkeypatch.setattr(extractors, "PdfReader", _FakePdfReader)

    with pytest.raises(ValueError, match=r"character limit"):
        extract_text_from_upload("long.pdf", b"%PDF-fake")

    assert calls["count"] == 2


def test_docx_early_char_cutoff_counts_separator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractors, "MAX_EXTRACTED_CHARS", 50)

    # 24 + 2 ("\n\n") + 24 == 50 -> exact boundary passes
    exact_docx = _build_docx_bytes(["A" * 24, "B" * 24])
    assert extract_text_from_upload("exact.docx", exact_docx) == ("A" * 24) + "\n\n" + ("B" * 24)

    # 25 + 2 ("\n\n") + 24 == 51 -> trips cutoff
    over_docx = _build_docx_bytes(["A" * 25, "B" * 24])
    with pytest.raises(ValueError, match=r"character limit"):
        extract_text_from_upload("over.docx", over_docx)


def test_epub_early_char_cutoff_stops_before_later_chapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(extractors, "MAX_EXTRACTED_CHARS", 50)
    epub_bytes = _build_epub_bytes(
        [
            ("chapter_01.xhtml", "A" * 30),
            ("chapter_02.xhtml", "B" * 30),
            ("chapter_03.xhtml", "C" * 30),
        ]
    )

    soup_calls = {"count": 0}

    def _counting_soup(*args, **kwargs):
        soup_calls["count"] += 1
        return RealBeautifulSoup(*args, **kwargs)

    monkeypatch.setattr(extractors, "BeautifulSoup", _counting_soup)

    with pytest.raises(ValueError, match=r"character limit"):
        extract_text_from_upload("long.epub", epub_bytes)

    assert soup_calls["count"] == 2


def test_epub_valid_extraction_skips_nav() -> None:
    epub_bytes = _build_epub_bytes([("chapter_01.xhtml", "Hello from chapter one.")])
    text = extract_text_from_upload("sample.epub", epub_bytes)
    assert "Hello from chapter one." in text


# ---------------------------------------------------------------------------
# 5. Baseline extension & .txt sanity checks
# ---------------------------------------------------------------------------

def test_unsupported_extension_rejected() -> None:
    with pytest.raises(ValueError, match=r"Unsupported file type"):
        extract_text_from_upload("notes.md", b"# Hello")


def test_txt_valid_and_error_cases() -> None:
    assert extract_text_from_upload("ch1.txt", "Hello world".encode("utf-8-sig")) == "Hello world"

    with pytest.raises(ValueError, match=r"UTF-8"):
        extract_text_from_upload("bad.txt", b"\xff\xfe\xfa")

    with pytest.raises(ValueError, match=r"empty"):
        extract_text_from_upload("empty.txt", b"   \n\t  ")
