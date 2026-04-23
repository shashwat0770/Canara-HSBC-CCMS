"""
upload.py — File ingestion & content extraction for CCMS Training Materials
Supports: PDF (.pdf), PowerPoint (.ppt, .pptx), Video (.mp4, .mov, .avi, .mkv)
"""
import io
import os


# ─────────────────────────────────────────────
# PDF Extraction — uses PyMuPDF (fitz)
# ─────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes, filename: str = "document.pdf") -> str:
    """Extract all text from a PDF file's pages, with multiple fallback modes."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        texts = []
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)

            # Try standard text extraction first
            text = page.get_text("text").strip()

            # Fallback 1: dict mode (captures more layout-aware text)
            if not text:
                try:
                    blocks = page.get_text("dict")["blocks"]
                    lines = []
                    for block in blocks:
                        if block.get("type") == 0:  # text block
                            for line in block.get("lines", []):
                                for span in line.get("spans", []):
                                    span_text = span.get("text", "").strip()
                                    if span_text:
                                        lines.append(span_text)
                    text = " ".join(lines).strip()
                except Exception:
                    pass

            # Fallback 2: rawdict / blocks mode
            if not text:
                try:
                    raw = page.get_text("blocks")
                    text = " ".join(
                        b[4].strip() for b in raw if len(b) > 4 and b[4].strip()
                    ).strip()
                except Exception:
                    pass

            if text:
                texts.append(f"[Page {page_num + 1}]\n{text}")

        doc.close()
        result = "\n\n".join(texts)
        if result.strip():
            return result
        return f"[Document: {filename}]\nThis file appears to be image-based or scanned. While full text extraction was limited, you can proceed with the project. The AI will generate topics based on the file nature."
    except Exception as e:
        return f"[Extraction Error for {filename}: {e}]\nYou can still proceed; the system will use fallback topics."


# ─────────────────────────────────────────────
# PPT Extraction — uses python-pptx
# ─────────────────────────────────────────────
def extract_text_from_ppt(file_bytes: bytes) -> str:
    """Extract all text from a PowerPoint file's slides."""
    try:
        from pptx import Presentation
        prs = Presentation(io.BytesIO(file_bytes))
        texts = []
        for slide_num, slide in enumerate(prs.slides, start=1):
            slide_texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_texts.append(shape.text.strip())
            if slide_texts:
                texts.append(f"[Slide {slide_num}]\n" + "\n".join(slide_texts))
        result = "\n\n".join(texts)
        return result if result.strip() else "[PPT loaded but no readable text found on slides.]"
    except Exception as e:
        return f"[PPT extraction error: {e}]"


# ─────────────────────────────────────────────
# Video — display only (no transcription)
# ─────────────────────────────────────────────
def extract_text_from_video(filename: str) -> str:
    """
    Video transcription is not supported via Groq directly.
    Returns a placeholder so the file is shown in the UI and
    the employee knows a video exists as training material.
    """
    return (
        f"[VIDEO FILE: {filename}]\n"
        "This video has been added as a training material reference. "
        "Please watch the video for detailed demonstrations. "
        "Key topics typically covered in call center training videos: "
        "call handling best practices, product demonstrations, objection handling role-plays, "
        "empathy techniques, and conversion strategies."
    )


# ─────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
PDF_EXTENSIONS = {".pdf"}
PPT_EXTENSIONS = {".ppt", ".pptx"}


def extract_content(filename: str, file_bytes: bytes) -> dict:
    """Main entry point. Extracts then organizes text if applicable."""
    raw_data = _extract_raw_content(filename, file_bytes)
    
    # Apply AI organization only to successful PDF/PPT extractions
    # This is now a non-blocking refinement; if it fails, we keep the raw text.
    if raw_data.get("type") in ("pdf", "ppt") and raw_data.get("extracted_text"):
        try:
            import agents
            raw_text = raw_data["extracted_text"]
            # We assume a2_organize_extracted_text is robust, but we guard it here
            organized = agents.a2_organize_extracted_text(raw_text)
            if organized and len(organized.strip()) > 50:
                raw_data["extracted_text"] = organized
                # Update preview since text changed
                raw_data["preview"] = organized[:200] + "…" if len(organized) > 200 else organized
        except Exception as e:
            print(f"Post-extraction organization skipped or failed: {e}")
            # Keep raw_text as is
            
    return raw_data

def _extract_raw_content(filename: str, file_bytes: bytes) -> dict:
    """Dispatches to correct extractor and returns raw results."""
    ext = os.path.splitext(filename.lower())[1]
    size_kb = round(len(file_bytes) / 1024, 1)

    if ext in PDF_EXTENSIONS:
        file_type = "pdf"
        extracted = extract_text_from_pdf(file_bytes, filename)
    elif ext in PPT_EXTENSIONS:
        file_type = "ppt"
        extracted = extract_text_from_ppt(file_bytes)
    elif ext in VIDEO_EXTENSIONS:
        file_type = "video"
        extracted = extract_text_from_video(filename)
    else:
        file_type = "unknown"
        extracted = f"[Unsupported file type: {ext}. Supported types: PDF, PPT/PPTX, MP4/MOV/AVI]"

    return {
        "filename": filename,
        "type": file_type,
        "size_kb": size_kb,
        "extracted_text": extracted,
        "success": True,
        "preview": extracted[:200] + "…" if len(extracted) > 200 else extracted,
    }


# Prefixes that indicate a failed/empty extraction — skip these from training context
_EXTRACTION_ERROR_PREFIXES = (
    "[PDF extraction error",
    "[PDF loaded but no",
    "[PPT extraction error",
    "[PPT loaded but no",
    "[Unsupported file type",
)


def is_extraction_error(text: str) -> bool:
    """Returns True if the extracted text is just an error/placeholder string."""
    stripped = text.strip()
    return any(stripped.startswith(prefix) for prefix in _EXTRACTION_ERROR_PREFIXES)


def merge_extracted_texts(uploaded_files: list) -> str:
    """
    Combines extracted text from all READABLE files (PDF + PPT only) into a
    single training context string. Videos are skipped entirely — their content
    is not transcribable and only adds noise.

    Each file gets a proportional share of the total character budget so no
    single large file crowds out the others.
    """
    if not uploaded_files:
        return ""

    # Step 1: skip videos and failed extractions
    text_files = [
        f for f in uploaded_files
        if f.get("type") not in ("video",)          # exclude videos
        and f.get("extracted_text")
        and not is_extraction_error(f["extracted_text"])
    ]

    # Fallback: if nothing passed filters (e.g. only videos uploaded) use everything
    if not text_files:
        text_files = [
            f for f in uploaded_files
            if f.get("extracted_text") and not is_extraction_error(f["extracted_text"])
        ]
    if not text_files:
        return ""  # nothing usable at all

    TOTAL_BUDGET = 20000  # larger budget now that video noise is removed
    n = len(text_files)
    per_file_budget = TOTAL_BUDGET // n

    parts = []
    leftover = 0

    for f in text_files:
        file_type_label = f["type"].upper()
        text = f["extracted_text"]

        budget = per_file_budget + leftover
        if len(text) <= budget:
            leftover = budget - len(text)
            snippet = text
        else:
            leftover = 0
            snippet = text[:budget]

        parts.append(
            f"=== SOURCE: {f['filename']} ({file_type_label}) ===\n{snippet}"
        )

    return "\n\n".join(parts)

