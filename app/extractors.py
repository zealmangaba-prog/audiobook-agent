import io
import os
import tempfile
import zipfile
import zlib
from pathlib import Path

import ebooklib
from bs4 import BeautifulSoup
from docx import Document
from ebooklib import epub
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".epub", ".docx"}

# Extraction guardrails (override anytime via environment variables)
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "60"))
MAX_ARCHIVE_ENTRIES = int(os.getenv("MAX_ARCHIVE_ENTRIES", "500"))
MAX_ARCHIVE_ENTRY_MB = float(os.getenv("MAX_ARCHIVE_ENTRY_MB", "10"))
MAX_ARCHIVE_ENTRY_BYTES = int(MAX_ARCHIVE_ENTRY_MB * 1024 * 1024)
MAX_ARCHIVE_UNCOMPRESSED_MB = float(os.getenv("MAX_ARCHIVE_UNCOMPRESSED_MB", "40"))
MAX_ARCHIVE_UNCOMPRESSED_BYTES = int(MAX_ARCHIVE_UNCOMPRESSED_MB * 1024 * 1024)
MAX_COMPRESSION_RATIO = float(os.getenv("MAX_COMPRESSION_RATIO", "100"))
RATIO_CHECK_MIN_BYTES = 1024 * 1024  # 1 MiB threshold avoids flagging tiny XML files
ZIP_READ_CHUNK_BYTES = 64 * 1024
MAX_EXTRACTED_CHARS = int(
    os.getenv("MAX_EXTRACTED_CHARS", os.getenv("MAX_TEXT_CHARS", "90000"))
)


def _validate_zip_archive(raw_bytes: bytes, label: str) -> None:
    """Checks ZIP headers and streams entries to guard against oversized archives."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ARCHIVE_ENTRIES:
                raise ValueError(
                    f"{label} archive contains too many files "
                    f"({len(infos):,}; max {MAX_ARCHIVE_ENTRIES:,})."
                )

            declared_total = 0
            for info in infos:
                if info.flag_bits & 0x1:
                    raise ValueError(
                        f"Password-protected {label} files are not supported."
                    )
                if info.file_size > MAX_ARCHIVE_ENTRY_BYTES:
                    raise ValueError(
                        f"{label} contains an entry larger than the "
                        f"{MAX_ARCHIVE_ENTRY_MB:g} MB uncompressed limit."
                    )
                declared_total += info.file_size
                if declared_total > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                    raise ValueError(
                        f"{label} expands beyond the "
                        f"{MAX_ARCHIVE_UNCOMPRESSED_MB:g} MB uncompressed limit."
                    )
                if (
                    info.file_size > RATIO_CHECK_MIN_BYTES
                    and (info.file_size / max(info.compress_size, 1))
                    > MAX_COMPRESSION_RATIO
                ):
                    raise ValueError(
                        f"{label} entry exceeds the allowed compression ratio "
                        f"({MAX_COMPRESSION_RATIO:g}x)."
                    )

            # Stream-decompress each entry so spoofed headers cannot bypass caps
            actual_total = 0
            for info in infos:
                if info.is_dir():
                    continue
                entry_actual = 0
                with zf.open(info, "r") as stream:
                    while True:
                        block = stream.read(ZIP_READ_CHUNK_BYTES)
                        if not block:
                            break
                        entry_actual += len(block)
                        actual_total += len(block)
                        if entry_actual > MAX_ARCHIVE_ENTRY_BYTES:
                            raise ValueError(
                                f"{label} contains an entry larger than the "
                                f"{MAX_ARCHIVE_ENTRY_MB:g} MB uncompressed limit."
                            )
                        if actual_total > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                            raise ValueError(
                                f"{label} expands beyond the "
                                f"{MAX_ARCHIVE_UNCOMPRESSED_MB:g} MB uncompressed limit."
                            )
                        if (
                            entry_actual > RATIO_CHECK_MIN_BYTES
                            and (entry_actual / max(info.compress_size, 1))
                            > MAX_COMPRESSION_RATIO
                        ):
                            raise ValueError(
                                f"{label} entry exceeds the allowed compression ratio "
                                f"({MAX_COMPRESSION_RATIO:g}x)."
                            )
    except ValueError:
        raise
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError, RuntimeError) as exc:
        raise ValueError(f"Could not read {label} archive: {exc}") from exc


def _extract_txt(raw_bytes: bytes) -> str:
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Please upload a UTF-8 encoded .txt file.") from exc


def _extract_pdf(raw_bytes: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        page_count = len(reader.pages)
        if page_count > MAX_PDF_PAGES:
            raise ValueError(
                f"PDF has {page_count:,} pages (max {MAX_PDF_PAGES:,} per job). "
                "Please split the PDF and upload one chapter at a time."
            )

        pages: list[str] = []
        total_chars = 0
        for page in reader.pages:
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            total_chars += len(page_text) + (2 if pages else 0)
            if total_chars > MAX_EXTRACTED_CHARS:
                raise ValueError(
                    f"Extracted PDF text exceeds the {MAX_EXTRACTED_CHARS:,}-character limit. "
                    "Please upload a shorter excerpt or single chapter."
                )
            pages.append(page_text)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    text = "\n\n".join(pages)
    if not text.strip():
        raise ValueError(
            "No selectable text found in this PDF (it may be scanned or image-only)."
        )
    return text


def _extract_epub(raw_bytes: bytes) -> str:
    _validate_zip_archive(raw_bytes, "EPUB")

    # Write to a temp file so reading works reliably across EbookLib versions
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        book = epub.read_epub(tmp_path, options={"ignore_ncx": True})
        sections: list[str] = []
        total_chars = 0
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            name = (item.get_name() or "").lower()
            if "nav" in name or "toc" in name:
                continue
            soup = BeautifulSoup(item.get_content(), "html.parser")
            chunk = soup.get_text(separator="\n", strip=True)
            if not chunk:
                continue
            total_chars += len(chunk) + (2 if sections else 0)
            if total_chars > MAX_EXTRACTED_CHARS:
                raise ValueError(
                    f"Extracted EPUB text exceeds the {MAX_EXTRACTED_CHARS:,}-character limit. "
                    "Please upload a shorter excerpt or single chapter."
                )
            sections.append(chunk)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read EPUB file: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    text = "\n\n".join(sections)
    if not text.strip():
        raise ValueError("No readable text found in this EPUB file.")
    return text


def _extract_docx(raw_bytes: bytes) -> str:
    _validate_zip_archive(raw_bytes, "DOCX")

    try:
        doc = Document(io.BytesIO(raw_bytes))
        paragraphs: list[str] = []
        total_chars = 0
        for p in doc.paragraphs:
            para = p.text.strip()
            if not para:
                continue
            total_chars += len(para) + (2 if paragraphs else 0)
            if total_chars > MAX_EXTRACTED_CHARS:
                raise ValueError(
                    f"Extracted DOCX text exceeds the {MAX_EXTRACTED_CHARS:,}-character limit. "
                    "Please upload a shorter excerpt or single chapter."
                )
            paragraphs.append(para)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read DOCX file: {exc}") from exc

    text = "\n\n".join(paragraphs)
    if not text.strip():
        raise ValueError("No readable text found in this DOCX file.")
    return text


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext or 'unknown'}'. Allowed: {allowed}")

    if ext == ".txt":
        text = _extract_txt(raw_bytes)
    elif ext == ".pdf":
        text = _extract_pdf(raw_bytes)
    elif ext == ".epub":
        text = _extract_epub(raw_bytes)
    else:
        text = _extract_docx(raw_bytes)

    if not text.strip():
        raise ValueError("Uploaded file is empty.")
    return text
