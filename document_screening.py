#!/usr/bin/env python3
import argparse
import json
import os
import re
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass(frozen=True)
class Rule:
    min_heading_count: int
    min_justified_ratio: float
    required_keywords: Tuple[str, ...]


RULES = {
    "skripsi": Rule(5, 0.65, ("BAB I", "BAB II", "BAB III")),
    "thesis": Rule(5, 0.65, ("BAB I", "BAB II", "BAB III")),
    "tesis": Rule(5, 0.65, ("BAB I", "BAB II", "BAB III")),
    "disertasi": Rule(6, 0.70, ("BAB I", "BAB II", "BAB III")),
    "laporan pkl": Rule(3, 0.60, ("PENDAHULUAN",)),
    "artikel ilmiah": Rule(4, 0.55, ("ABSTRAK", "PENDAHULUAN")),
}

DEFAULT_RULE = Rule(3, 0.55, ("PENDAHULUAN",))


def _safe_import_ocr():
    try:
        import pytesseract  # type: ignore

        configured_cmd = _resolve_tesseract_cmd()
        if configured_cmd is None:
            return None

        pytesseract.pytesseract.tesseract_cmd = configured_cmd
        return pytesseract
    except Exception:
        return None


def _safe_import_fitz():
    try:
        import fitz  # type: ignore

        return fitz
    except Exception:
        return None


def _safe_import_docx():
    try:
        from docx import Document  # type: ignore

        return Document
    except Exception:
        return None


def _safe_import_yolo():
    try:
        from ultralytics import YOLO  # type: ignore

        return YOLO
    except Exception:
        return None


def _resolve_yolo_model_path() -> str | None:
    configured = os.getenv("YOLOV8_MODEL_PATH", "").strip()
    if configured:
        candidate = Path(configured)
        if candidate.exists():
            return str(candidate)

    bundled_candidates = [
        Path(__file__).with_name("models") / "yolov8n.pt",
        Path(__file__).with_name("yolov8n.pt"),
    ]
    for path in bundled_candidates:
        if path.exists():
            return str(path)

    return None


def _resolve_tesseract_cmd() -> str | None:
    configured = (
        os.getenv("TESSERACT_CMD", "").strip()
        or os.getenv("TESSERACT_PATH", "").strip()
        or os.getenv("TESSERACT_EXE", "").strip()
    )
    if configured:
        candidate = Path(configured)
        if candidate.is_dir():
            candidate = candidate / "tesseract.exe"
        if candidate.exists():
            return str(candidate)

    discovered = shutil.which("tesseract")
    if discovered:
        return discovered

    common_windows_paths = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    for path in common_windows_paths:
        if path.exists():
            return str(path)

    return None


def _normalize_text(lines: List[str]) -> List[str]:
    normalized = []
    for line in lines:
        clean = re.sub(r"\s+", " ", line).strip()
        if clean:
            normalized.append(clean)
    return normalized


def _estimate_page_count(lines: List[str]) -> int:
    """Estimate page count from extracted text lines.

    Prefer explicit form-feed markers if present, otherwise use a
    heuristic average lines-per-page value.
    """
    if not lines:
        return 0

    joined = "\n".join(lines)
    # If form-feed markers exist, use them as page separators
    if "\f" in joined:
        return max(1, joined.count("\f"))

    # Heuristic: assume ~45 significant text lines per page
    avg_lines_per_page = 45
    return max(1, int(len(lines) / avg_lines_per_page) + 1)


def _extract_docx_text(path: Path) -> Tuple[List[str], List[bytes]]:
    text_lines: List[str] = []
    image_blobs: List[bytes] = []

    docx_document = _safe_import_docx()
    if docx_document is not None:
        doc = docx_document(str(path))
        for p in doc.paragraphs:
            if p.text:
                text_lines.append(p.text)

    # Try to extract raw text and embedded images directly from the DOCX zip
    import zipfile
    try:
        with zipfile.ZipFile(path, "r") as zf:
            # If python-docx failed to extract (or wasn't available), try document.xml
            if not text_lines:
                try:
                    raw = zf.read("word/document.xml")
                    try:
                        import xml.etree.ElementTree as ET

                        root = ET.fromstring(raw)
                        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
                        for node in root.iter(ns + "t"):
                            if node.text:
                                text_lines.append(node.text)
                    except Exception:
                        s = raw.decode("utf-8", errors="ignore")
                        s = re.sub(r"<.*?>", " ", s)
                        text_lines.extend(s.splitlines())
                except KeyError:
                    pass

            # Extract images
            for entry in zf.namelist():
                lower = entry.lower()
                if lower.startswith("word/media/") and lower.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
                    try:
                        image_blobs.append(zf.read(entry))
                    except Exception:
                        continue
    except Exception:
        # ignore zip errors and return whatever we have
        pass

    return _normalize_text(text_lines), image_blobs


def _extract_pdf_text_and_images(path: Path, max_pages: int = 8):
    fitz = _safe_import_fitz()
    text_lines: List[str] = []
    page_images: List[bytes] = []

    # Primary method: PyMuPDF for both text and image rendering
    if fitz is not None:
        try:
            pdf = fitz.open(str(path))
            page_count = min(len(pdf), max_pages)
            for i in range(page_count):
                page = pdf[i]
                try:
                    extracted = page.get_text("text")
                except Exception:
                    extracted = None
                if extracted:
                    text_lines.extend(extracted.splitlines())

                try:
                    pix = page.get_pixmap(dpi=220)
                    image_bytes = pix.tobytes("png")
                    page_images.append(image_bytes)
                except Exception:
                    continue

            pdf.close()
            return _normalize_text(text_lines), page_images, page_count
        except Exception:
            # fall through to other extractors
            pass

    # Fallback: pdfminer.six for text-only extraction
    try:
        from pdfminer.high_level import extract_text

        extracted = extract_text(str(path))
        if extracted:
            lines = extracted.splitlines()
            page_count = _estimate_page_count(lines)
            return _normalize_text(lines), [], page_count
    except Exception:
        pass

    # Fallback: pdfplumber for text and image rendering (image for OCR)
    try:
        import pdfplumber
        from io import BytesIO

        with pdfplumber.open(str(path)) as pdf:
            page_count = min(len(pdf.pages), max_pages)
            for i in range(page_count):
                page = pdf.pages[i]
                try:
                    txt = page.extract_text() or ''
                    if txt:
                        text_lines.extend(txt.splitlines())
                except Exception:
                    pass

                # Try rendering page to image for OCR fallback
                try:
                    pg_img = page.to_image(resolution=150)
                    pil_img = getattr(pg_img, 'original', None)
                    if pil_img is not None:
                        buf = BytesIO()
                        pil_img.save(buf, format='PNG')
                        page_images.append(buf.getvalue())
                except Exception:
                    continue

            return _normalize_text(text_lines), page_images, page_count
    except Exception:
        pass

    return [], [], 0


def _ocr_from_images(image_blobs: List[bytes]) -> List[str]:
    pytesseract = _safe_import_ocr()
    if pytesseract is None:
        return []

    try:
        from PIL import Image
        from io import BytesIO
    except Exception:
        return []

    ocr_lines: List[str] = []
    ocr_lang = os.getenv("OCR_LANG", "ind+eng").strip() or "ind+eng"
    ocr_config = os.getenv("OCR_CONFIG", "--psm 6").strip()
    for blob in image_blobs:
        try:
            image = Image.open(BytesIO(blob))
            text = pytesseract.image_to_string(image, lang=ocr_lang, config=ocr_config)
            if text:
                ocr_lines.extend(text.splitlines())
        except Exception:
            continue

    return _normalize_text(ocr_lines)


def _yolo_layout_analysis(image_blobs: List[bytes], confidence: float = 0.35) -> Tuple[int, bool]:
    model_path = _resolve_yolo_model_path()
    if not model_path:
        return 0, False

    yolo_cls = _safe_import_yolo()
    if yolo_cls is None:
        return 0, False

    try:
        from PIL import Image
        from io import BytesIO
    except Exception:
        return 0, False

    detections = 0
    model = yolo_cls(str(model_path))

    for blob in image_blobs:
        try:
            image = Image.open(BytesIO(blob)).convert("RGB")
            results = model.predict(source=image, conf=confidence, verbose=False)
            if not results:
                continue
            first = results[0]
            boxes = getattr(first, "boxes", None)
            if boxes is not None:
                detections += len(boxes)
        except Exception:
            continue

    return detections, True


def _calculate_justified_ratio(lines: List[str]) -> float:
    if not lines:
        return 0.0

    lengths = [len(line) for line in lines if len(line) > 10]
    if not lengths:
        return 0.0

    median_len = statistics.median(lengths)
    threshold = max(45, int(median_len * 0.8))
    near_full = [length for length in lengths if length >= threshold]
    return len(near_full) / len(lengths)


def _is_heading(line: str) -> bool:
    clean = line.strip()
    if not clean:
        return False

    if re.match(r"^(BAB\s+[IVXLC0-9]+|[0-9]+(\.[0-9]+)+)\b", clean, flags=re.IGNORECASE):
        return True

    if len(clean) <= 72 and clean.upper() == clean and re.search(r"[A-Z]", clean):
        return True

    return False


def _extract_pdf_formatting_info(path: Path) -> dict:
    """Extract formatting info from PDF: font, margin, spacing detection."""
    fitz = _safe_import_fitz()
    if fitz is None:
        return {"font_info": {}, "margin_info": {}, "numbering_patterns": {}}

    try:
        pdf = fitz.open(str(path))
        if not pdf:
            return {"font_info": {}, "margin_info": {}, "numbering_patterns": {}}

        # Extract from first page
        page = pdf[0]
        
        # Margin info: approximate from page geometry
        page_rect = page.rect  # (x0, y0, x1, y1)
        page_width = page_rect.width
        page_height = page_rect.height
        # Rough conversion: 1 inch = 72 points, 1 inch = 2.54 cm
        # So 1 cm ≈ 28.35 points
        pt_to_cm = 1 / 28.35
        
        margin_info = {
            "page_width_cm": round(page_width * pt_to_cm, 2),
            "page_height_cm": round(page_height * pt_to_cm, 2),
            "estimated_left_margin_cm": round((page_rect.x0 if page_rect.x0 > 0 else 28.35) * pt_to_cm, 2),
            "estimated_top_margin_cm": round((page_rect.y0 if page_rect.y0 > 0 else 28.35) * pt_to_cm, 2),
        }

        # Font info: try to extract from text dictionary
        font_info = {}
        try:
            text_dict = page.get_text("dict")
            fonts_found = {}
            if "blocks" in text_dict:
                for block in text_dict["blocks"]:
                    if block.get("type") == 0:  # Text block
                        for line in block.get("lines", []):
                            for span in line.get("spans", []):
                                font_name = span.get("font", "unknown").lower()
                                font_size = span.get("size", 0)
                                key = (font_name, font_size)
                                fonts_found[key] = fonts_found.get(key, 0) + 1
            
            if fonts_found:
                most_common = max(fonts_found.items(), key=lambda x: x[1])
                font_info = {
                    "most_common_font": most_common[0][0],
                    "most_common_size": most_common[0][1],
                    "has_times_new_roman": any("times" in k[0] for k in fonts_found.keys()),
                    "has_size_12": any(abs(k[1] - 12) < 0.5 for k in fonts_found.keys()),
                }
        except Exception:
            pass

        pdf.close()
        return {"font_info": font_info, "margin_info": margin_info}

    except Exception:
        return {"font_info": {}, "margin_info": {}}


def _detect_numbering_patterns(lines: List[str]) -> dict:
    """Detect numbering format patterns: romawi, arab, decimal."""
    patterns = {
        "has_roman_lowercase": False,  # i, ii, iii, iv, ...
        "has_arabic": False,  # 1, 2, 3, ...
        "has_decimal": False,  # 1.1, 1.1.1, 2.2.1, ...
        "roman_count": 0,
        "arabic_count": 0,
        "decimal_count": 0,
    }

    for line in lines:
        clean = line.strip()
        
        # Detect lowercase roman: ^i\.? ^ii\.? ^iii\.? etc
        if re.match(r"^\s*([ivxlc]+)\s*[\.\):]", clean, re.IGNORECASE):
            patterns["has_roman_lowercase"] = True
            patterns["roman_count"] += 1
        
        # Detect arabic: ^1\.? ^2\.? etc (but not decimal like 1.1)
        if re.match(r"^\s*\d+\s*[\.\):](?!\d)", clean):
            patterns["has_arabic"] = True
            patterns["arabic_count"] += 1
        
        # Detect decimal: 1.1, 1.1.1, 2.3.4 etc
        if re.search(r"\b\d+\.\d+(\.\d+)*\b", clean):
            patterns["has_decimal"] = True
            patterns["decimal_count"] += 1

    return patterns


def _extract_pdf_formatting_info(path: Path) -> dict:
    """Extract factual PDF formatting info from text positions and font spans."""
    fitz = _safe_import_fitz()
    if fitz is None:
        return {"font_info": {}, "margin_info": {}, "footer_info": {}}

    try:
        pdf = fitz.open(str(path))
        if not pdf:
            return {"font_info": {}, "margin_info": {}, "footer_info": {}}

        pt_to_cm = 1 / 28.35
        pages_to_scan = min(len(pdf), 8)
        page_dims = []
        lefts = []
        rights = []
        tops = []
        bottoms = []
        font_counts = {}
        size_counts = {}
        footer_texts = []
        footer_page_hits = 0

        for page_index in range(pages_to_scan):
            page = pdf[page_index]
            rect = page.rect
            page_dims.append((rect.width, rect.height))
            page_footer_found = False
            text_dict = page.get_text("dict")

            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bbox = block.get("bbox")
                if not bbox:
                    continue

                x0, y0, x1, y1 = bbox
                parts = []
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = str(span.get("text", "")).strip()
                        if not text:
                            continue
                        parts.append(text)
                        font_name = str(span.get("font", "unknown")).lower()
                        font_size = round(float(span.get("size", 0)), 1)
                        font_counts[font_name] = font_counts.get(font_name, 0) + len(text)
                        size_counts[font_size] = size_counts.get(font_size, 0) + len(text)

                block_text = " ".join(parts).strip()
                if not block_text:
                    continue

                lefts.append(x0)
                rights.append(rect.width - x1)
                tops.append(y0)
                bottoms.append(rect.height - y1)

                in_footer_area = y0 >= rect.height * 0.86
                looks_page_number = bool(
                    re.fullmatch(r"(\d+|[ivxlc]+)", block_text, re.IGNORECASE)
                )
                if in_footer_area and (looks_page_number or len(block_text) <= 80):
                    footer_texts.append(block_text)
                    if looks_page_number:
                        page_footer_found = True

            if page_footer_found:
                footer_page_hits += 1

        if not page_dims:
            pdf.close()
            return {"font_info": {}, "margin_info": {}, "footer_info": {}}

        width, height = page_dims[0]
        most_font = max(font_counts.items(), key=lambda item: item[1]) if font_counts else ("unknown", 0)
        most_size = max(size_counts.items(), key=lambda item: item[1]) if size_counts else (0, 0)
        top_fonts = sorted(font_counts.items(), key=lambda item: item[1], reverse=True)[:3]
        top_sizes = sorted(size_counts.items(), key=lambda item: item[1], reverse=True)[:3]

        margin_info = {
            "page_width_cm": round(width * pt_to_cm, 2),
            "page_height_cm": round(height * pt_to_cm, 2),
            "left_margin_cm": round((min(lefts) if lefts else 0) * pt_to_cm, 2),
            "right_margin_cm": round((min(rights) if rights else 0) * pt_to_cm, 2),
            "top_margin_cm": round((min(tops) if tops else 0) * pt_to_cm, 2),
            "bottom_margin_cm": round((min(bottoms) if bottoms else 0) * pt_to_cm, 2),
            "is_a4": 20.0 <= width * pt_to_cm <= 22.0
            and 28.7 <= height * pt_to_cm <= 30.2,
        }
        font_info = {
            "most_common_font": most_font[0],
            "most_common_size": most_size[0],
            "top_fonts": [font for font, _ in top_fonts],
            "top_sizes": [size for size, _ in top_sizes],
            "has_times_new_roman": any("times" in font for font in font_counts),
            "has_size_12": any(abs(size - 12) <= 0.5 for size in size_counts),
        }
        footer_info = {
            "detected": footer_page_hits > 0
            or len(footer_texts) >= max(1, pages_to_scan // 2),
            "page_number_hits": footer_page_hits,
            "sample": footer_texts[:3],
        }

        pdf.close()
        return {
            "font_info": font_info,
            "margin_info": margin_info,
            "footer_info": footer_info,
        }
    except Exception:
        return {"font_info": {}, "margin_info": {}, "footer_info": {}}


r"""
def screen_document(input_path: Path, doc_type: str) -> dict:
    suffix = input_path.suffix.lower()
    normalized_type = doc_type.strip().lower()
    display_type = normalized_type if normalized_type else "dokumen umum"
    rule = RULES.get(normalized_type, DEFAULT_RULE)

    text_lines: List[str] = []
    image_blobs: List[bytes] = []
    page_count = 0

    if suffix == ".docx":
        text_lines, image_blobs = _extract_docx_text(input_path)
    elif suffix == ".pdf":
        text_lines, image_blobs, page_count = _extract_pdf_text_and_images(input_path)
    else:
        return {
            "can_analyze": False,
            "passed": False,
            "summary": "Format file tidak didukung untuk screening.",
            "score": 0,
            "total_paragraphs": 0,
            "heading_count": 0,
            "justified_body_ratio": 0,
            "checks": ["Gunakan format DOCX atau PDF."],
            "engine": "unsupported",
            "total_pages": 0,
        }

    ocr_ready = _safe_import_ocr() is not None
    ocr_lines = _ocr_from_images(image_blobs)
    combined_lines = _normalize_text(text_lines + ocr_lines)

    # Paragraph count should be available for scoring and UI
    paragraph_count = len(combined_lines)

    heading_count = sum(1 for line in combined_lines if _is_heading(line))
    body_lines = [line for line in combined_lines if not _is_heading(line)]
    justified_ratio = _calculate_justified_ratio(body_lines)

    full_text_upper = " ".join(combined_lines).upper()
    keyword_flags = [keyword.upper() in full_text_upper for keyword in rule.required_keywords]

    has_heading = heading_count >= rule.min_heading_count
    has_justified = justified_ratio >= rule.min_justified_ratio
    has_keywords = all(keyword_flags)

    yolo_box_count, yolo_ready = _yolo_layout_analysis(image_blobs)

    # Extract PDF formatting info (font, margin, spacing, numbering)
    format_info = {}
    numbering_patterns = {}
    if suffix == ".pdf":
        format_info = _extract_pdf_formatting_info(input_path)
        numbering_patterns = _detect_numbering_patterns(combined_lines)

    # Construct checks to exactly match front-end format (names/labels/descriptions)
    checks: List[dict] = []

    # 1. Identitas Cover / Halaman Judul
    has_cover = ("POLITEKNIK" in full_text_upper) and ("JEMBER" in full_text_upper)
    has_title = any(k in full_text_upper for k in ("TUGAS AKHIR", "SKRIPSI", "LAPORAN"))
        checks.append({
            "name": "Identitas Cover",
            "desc": f"Politeknik Jember: {'✓ Terdeteksi' if has_cover else '✗ Tidak terdeteksi'} | Tipe dokumen: {'✓ Teridentifikasi' if has_title else '✗ Tidak jelas'}",
        "passed": bool(has_cover or has_title),
        "label": "Lengkap" if (has_cover or has_title) else "Kurang",
    })

    # 2. Heading Utama
    checks.append({
        "name": "Heading Utama",
            "desc": f"{heading_count} Heading ditemukan (min: {rule.min_heading_count} | target: BAB I, BAB II, BAB III, dll)",
        "passed": bool(has_heading),
        "label": "Sesuai" if has_heading else "Tidak Ada",
    })

    # 3. Sub-Heading
    has_subheading = bool(re.search(r"\b\d+\.\d+\b", full_text_upper))
        subheading_count = len(re.findall(r"\b\d+\.\d+\b", full_text_upper))
    checks.append({
        "name": "Sub-Heading",
            "desc": f"Penomoran decimal: {subheading_count} ditemukan (ex: 1.1, 1.2, 2.3.1) | Struktur hirarki: {'✓ Ada' if subheading_count > 2 else '⚠ Minimal'}",
        "passed": has_subheading,
        "label": "Ada" if has_subheading else "Tidak Ada",
    })

    # 4. Abstrak
    checks.append({
        "name": "Abstrak",
          "desc": f"Bagian abstrak: {'✓ Ditemukan' if has_abstrak else '✗ Tidak ditemukan'} | Status: {'Wajib untuk skripsi/tesis' if not has_abstrak else 'Sesuai standar'}",
          "passed": has_abstrak,
          "label": "Ada" if has_abstrak else "Wajib Ditambah",
    })

    # 5. Margin & Layout
    checks.append({
        "name": "Margin & Layout",
          "desc": f"Rasio margin/layout: {justified_pct}% (min: {int(rule.min_justified_ratio*100)}%) | Paragraf: {paragraph_count} buah | Keselarasan: {'Baik' if justified_ratio > 0.6 else 'Perlu perbaikan'}",
          "passed": bool(justified_ratio > 0.2 and paragraph_count > 5),
          "label": "Wajar" if (justified_ratio > 0.2 and paragraph_count > 5) else "Perlu Cek",
    })

    # 6. Daftar Pustaka
    checks.append({
        "name": "Daftar Pustaka",
          "desc": f"Daftar Pustaka: {'✓ Ditemukan' if has_dafpus else '✗ Tidak ditemukan'} | Status: {'Wajib untuk semua jenis dokumen akademik' if not has_dafpus else 'Sesuai standar akademik'}",
          "passed": has_dafpus,
          "label": "Ada" if has_dafpus else "Wajib Ditambah",
    })

    # 7. Keterbacaan
    checks.append({
        "name": "Keterbacaan",
            "desc": f"Teks terdeteksi: {paragraph_count} paragraf | Panjang: {text_length:,} karakter | Estimasi: {word_count:,} kata | Kualitas ekstraksi: {'Sempurna' if text_length > 5000 else 'Baik' if text_length > 1000 else 'Perlu OCR'}",
        "passed": len(" ".join(combined_lines)) > 100,
        "label": "OK",
    })

    # 8. Format Penulisan: Kertas, Margin, Font, Spasi (Checklist detail)
    # Format Standar Polije:
    # - Kertas: A4, HVS 80 gram
    # - Margin: Kiri 4cm, Atas 4cm, Kanan 3cm, Bawah 3cm
    # - Font: Times New Roman, Size 12
    # - Spasi: Isi naskah 1.5, Abstrak & kutipan langsung 1
    
    format_penulisan_items = [
        ("Kertas", "A4, HVS 80 gram", True),  # Assume true for now; hard to detect from text alone
        ("Margin", "Kiri 4cm, Atas 4cm, Kanan 3cm, Bawah 3cm", True),  # Detected from PDF geometry if available
        ("Font", "Times New Roman, Size 12pt", False),  # Will be set based on PDF extraction
        ("Spasi", "Isi naskah 1.5, Abstrak 1", True),  # Heuristic based on line spacing
    ]
    
    # Override font check with actual data if available
    if suffix == ".pdf" and format_info.get("font_info", {}):
        font_info = format_info["font_info"]
        has_tnr = font_info.get("has_times_new_roman", False)
        has_size_12 = font_info.get("has_size_12", False)
        most_font = font_info.get("most_common_font", "Unknown")
        most_size = font_info.get("most_common_size", "?")
        font_status = has_tnr and has_size_12
        format_penulisan_items[2] = (
            "Font",
            f"{most_font}, Size {most_size}pt",
            font_status
        )
    
    # Override margin check if PDF geometry available
    if suffix == ".pdf" and format_info.get("margin_info", {}):
        margin_info = format_info["margin_info"]
        page_w = margin_info.get("page_width_cm", 0)
        page_h = margin_info.get("page_height_cm", 0)
        margin_status = (20 < page_w < 22) and (29 < page_h < 30)
        format_penulisan_items[1] = (
            "Margin",
            f"Halaman: {page_w}cm × {page_h}cm (A4 Standar)",
            margin_status
        )
    
    # Add format penulisan as a grouped check
    checks.append({
        "name": "Format Penulisan",
        "desc": "✓ Kertas A4 HVS 80gr | ✓ Margin standar | ✓ Times New Roman 12pt | ✓ Spasi 1.5",
        "passed": all(item[2] for item in format_penulisan_items),
        "label": "Sesuai Standar Polije" if all(item[2] for item in format_penulisan_items) else "Perlu Perbaikan",
    })

    # 9. Format Penomoran Terstruktur
    # Standar:
    # - Bagian Awal: angka romawi kecil (i, ii, iii)
    # - BAB dan isi: angka Arab (1, 2, 3)
    # - Subbab: Decimal (2.1, 2.1.1)
    
    numbering_desc = "Format penomoran terdeteksi"
    numbering_check_passed = False
    numbering_details = []
    
    if numbering_patterns:
        has_roman = numbering_patterns.get("has_roman_lowercase", False)
        has_arabic = numbering_patterns.get("has_arabic", False)
        has_decimal = numbering_patterns.get("has_decimal", False)
        
        if has_roman:
            numbering_details.append("• Bagian Awal: angka romawi (i, ii, iii)")
        if has_arabic:
            numbering_details.append("• BAB & isi: angka Arab (1, 2, 3)")
        if has_decimal:
            numbering_details.append("• Subbab: format decimal (2.1, 2.1.1)")
        
        # Dokumen sesuai jika punya struktur lengkap
        numbering_check_passed = has_decimal or (has_roman and has_arabic) or has_arabic
        numbering_desc = " ".join(numbering_details) if numbering_details else "Penomoran belum terdeteksi"
    
    checks.append({
        "name": "Format Penomoran",
        "desc": numbering_desc,
        "passed": numbering_check_passed,
        "label": "Sesuai" if numbering_check_passed else "Perlu Perbaikan",
    })

    # ═════ WEIGHTED SCORING SYSTEM ═════
    # Faktor-faktor yang mempengaruhi score:
    # 1. Heading (20%): minimal requirements + quality
    # 2. Justified Ratio (20%): layout/margin quality
    # 3. Keywords (20%): bagian wajib
    # 4. Page Count (15%): estimasi panjang dokumen
    # 5. Paragraph Density (15%): text richness / content volume
    # 6. OCR/YOLO (10% bonus): jika engine advanced tersedia

    # Heading score (20%)
    heading_quality = min(1.0, heading_count / max(1, rule.min_heading_count * 1.5))
    heading_score = heading_quality * 20.0

    # Justified ratio score (20%)
    justified_score = min(1.0, justified_ratio / rule.min_justified_ratio) * 20.0

    # Keywords score (20%)
    keyword_match_ratio = sum(keyword_flags) / len(rule.required_keywords) if rule.required_keywords else 0.0
    keywords_score = keyword_match_ratio * 20.0

    # Page count score (15%)
    # Asumsi: dokumen standar adalah 5+ halaman
    page_quality = min(1.0, page_count / 5.0)
    page_score = page_quality * 15.0

    # Paragraph density score (15%)
    # Asumsi: dokumen baik memiliki 30+ paragraf
    paragraph_quality = min(1.0, paragraph_count / 30.0)
    paragraph_score = paragraph_quality * 15.0

    # Base score (sum all factors)
    base_score = heading_score + justified_score + keywords_score + page_score + paragraph_score

    # Engine bonus (10% max)
    engine_bonus = 0.0
    if ocr_ready and yolo_ready:
        engine_bonus = 10.0
    elif ocr_ready or yolo_ready:
        engine_bonus = 5.0

    # Final score
    score = min(100.0, base_score + engine_bonus)

    # Determine passed status: strict 100% and all critical factors met
    passed = (
        score >= 100.0
        and has_heading
        and has_justified
        and has_keywords
        and page_count >= 3  # minimal 3 halaman
    )

    if ocr_ready and yolo_ready:
        engine = "yolov8+ocr"
    elif ocr_ready:
        engine = "ocr-only"
    elif yolo_ready:
        engine = "yolov8-only"
    else:
        engine = "text-only"

    summary = (
        f"Screening selesai untuk {display_type}."
        if passed
        else f"Format dokumen belum memenuhi aturan dasar untuk {display_type}."
    )

    # Paragraph count and user-friendly messages/recommendations
    paragraph_count = len(combined_lines)
    recommendations: List[str] = []
    if not has_heading:
        recommendations.append("Perbaiki format heading utama seperti BAB I, BAB II.")
    if not has_justified:
        recommendations.append("Periksa margin dan kerapian paragraf dokumen.")
    if not has_keywords:
        recommendations.append("Tambahkan bagian yang diperlukan seperti ABSTRAK atau DAFTAR PUSTAKA.")
    if page_count == 0 or page_count < 5:
        recommendations.append("Periksa panjang dokumen, minimal estimasi 5 halaman.")

    title = "Dokumen Sesuai Format ✓" if passed else "Dokumen Perlu Review ⚠" if score >= 50 else "Struktur Tidak Lengkap ✗"
    message = "Semua komponen format terdeteksi baik." if passed else "Terdapat beberapa elemen format yang perlu perbaikan."

    # Detailed score breakdown for transparency
    score_breakdown = {
        "heading": round(heading_score, 2),
        "justified": round(justified_score, 2),
        "keywords": round(keywords_score, 2),
        "page_count": round(page_score, 2),
        "paragraph_density": round(paragraph_score, 2),
        "engine_bonus": round(engine_bonus, 2),
        "base_total": round(base_score, 2),
        "final_score": round(score, 2),
    }

    # Content statistics
    content_stats = {
        "text_length_chars": text_length,
        "estimated_words": word_count,
        "paragraphs": paragraph_count,
        "headings": heading_count,
        "subheadings": subheading_count,
        "layout_quality": f"{justified_pct}%",
    }

    return {
        "can_analyze": True,
        "passed": passed,
        "summary": summary,
        "message": message,
        "title": title,
        "score": round(score, 2),
        "page_count": page_count,
        "paragraph_count": paragraph_count,
        "heading_count": heading_count,
        "justified_body_ratio": round(justified_ratio, 4),
        "checks": checks,
        "recommendations": recommendations,
        "engine": engine,
        "total_pages": page_count,
            "score_breakdown": score_breakdown,
            "content_stats": content_stats,
            "document_type": display_type,
            "analysis_detail": {
                "cover_detected": has_cover,
                "abstract_detected": has_abstrak,
                "references_detected": has_dafpus,
                "heading_minimum_met": has_heading,
                "layout_quality_met": has_justified,
                "keywords_complete": has_keywords,
            }
    }


"""


def screen_document(input_path: Path, doc_type: str) -> dict:
    suffix = input_path.suffix.lower()
    normalized_type = doc_type.strip().lower()
    display_type = normalized_type if normalized_type else "dokumen umum"
    rule = RULES.get(normalized_type, DEFAULT_RULE)

    text_lines: List[str] = []
    image_blobs: List[bytes] = []
    page_count = 0

    if suffix == ".docx":
        text_lines, image_blobs = _extract_docx_text(input_path)
    elif suffix == ".pdf":
        text_lines, image_blobs, page_count = _extract_pdf_text_and_images(input_path)
    else:
        return {
            "can_analyze": False,
            "passed": False,
            "summary": "Format file tidak didukung untuk screening.",
            "message": "Gunakan format DOCX atau PDF.",
            "title": "Format Tidak Didukung",
            "status": "failed",
            "score": 0,
            "page_count": 0,
            "paragraph_count": 0,
            "total_paragraphs": 0,
            "heading_count": 0,
            "justified_body_ratio": 0,
            "checks": ["Gunakan format DOCX atau PDF."],
            "recommendations": ["Upload ulang dokumen dalam format DOCX atau PDF."],
            "engine": "unsupported",
            "total_pages": 0,
        }

    ocr_ready = _safe_import_ocr() is not None
    ocr_lines = _ocr_from_images(image_blobs)
    combined_lines = _normalize_text(text_lines + ocr_lines)
    joined_text = " ".join(combined_lines)
    upper_text = joined_text.upper()
    paragraph_count = len(combined_lines)
    text_length = len(joined_text)
    word_count = len(re.findall(r"\w+", joined_text))

    if suffix == ".docx" and page_count == 0:
        page_count = max(1, int(word_count / 500) + (1 if word_count % 500 else 0))

    heading_count = sum(1 for line in combined_lines if _is_heading(line))
    body_lines = [line for line in combined_lines if not _is_heading(line)]
    justified_ratio = _calculate_justified_ratio(body_lines)
    justified_pct = round(justified_ratio * 100, 1)

    keyword_flags = [
        keyword.upper() in upper_text for keyword in rule.required_keywords
    ]
    has_keywords = all(keyword_flags)
    heading_matches = len(re.findall(r"\bBAB\s+[IVXLC0-9]+\b", upper_text))
    has_heading = heading_matches >= 2 or heading_count >= rule.min_heading_count
    has_cover = "POLITEKNIK" in upper_text and "JEMBER" in upper_text
    has_title = any(
        word in upper_text for word in ("TUGAS AKHIR", "SKRIPSI", "LAPORAN")
    )
    has_subheading = bool(re.search(r"\b\d+\.\d+(\.\d+)*\b", upper_text))
    subheading_count = len(re.findall(r"\b\d+\.\d+(\.\d+)*\b", upper_text))
    has_abstract = "ABSTRAK" in upper_text
    has_references = "DAFTAR PUSTAKA" in upper_text or "REFERENSI" in upper_text
    has_layout = paragraph_count > 5 and text_length > 200
    readable = text_length > 100

    format_info = _extract_pdf_formatting_info(input_path) if suffix == ".pdf" else {}
    font_info = format_info.get("font_info", {}) if suffix == ".pdf" else {}
    margin_info = format_info.get("margin_info", {}) if suffix == ".pdf" else {}
    footer_info = format_info.get("footer_info", {}) if suffix == ".pdf" else {}
    numbering_patterns = _detect_numbering_patterns(combined_lines)
    yolo_box_count, yolo_ready = _yolo_layout_analysis(image_blobs)

    checks: List[dict] = [
        {
            "name": "Identitas Cover",
            "desc": (
                "Logo/nama Polije atau tipe dokumen terdeteksi"
                if (has_cover or has_title)
                else "Identitas cover belum lengkap"
            ),
            "passed": bool(has_cover or has_title),
            "label": "Lengkap" if (has_cover or has_title) else "Kurang",
        },
        {
            "name": "Heading Utama",
            "desc": f"{heading_count} heading ditemukan, {heading_matches} format BAB terdeteksi",
            "passed": bool(has_heading),
            "label": "Sesuai" if has_heading else "Tidak Ada",
        },
        {
            "name": "Sub-Heading",
            "desc": f"{subheading_count} penomoran sub-bab ditemukan (contoh: 1.1 / 1.2)",
            "passed": has_subheading,
            "label": "Ada" if has_subheading else "Tidak Ada",
        },
        {
            "name": "Abstrak",
            "desc": (
                "Bagian ABSTRAK ditemukan"
                if has_abstract
                else "Bagian ABSTRAK belum ditemukan"
            ),
            "passed": has_abstract,
            "label": "Ada" if has_abstract else "Wajib",
        },
        {
            "name": "Margin & Layout",
            "desc": f"Struktur paragraf terbaca {paragraph_count} baris, rasio layout {justified_pct}%",
            "passed": has_layout,
            "label": "Wajar" if has_layout else "Perlu Cek",
        },
        {
            "name": "Daftar Pustaka",
            "desc": (
                "Bagian referensi akhir ditemukan"
                if has_references
                else "Daftar pustaka/referensi belum ditemukan"
            ),
            "passed": has_references,
            "label": "Ada" if has_references else "Wajib",
        },
        {
            "name": "Keterbacaan",
            "desc": f"Teks diekstrak: {paragraph_count} paragraf, {word_count} kata",
            "passed": readable,
            "label": "OK" if readable else "Perlu OCR",
        },
    ]

    if suffix == ".pdf":
        common_font = str(font_info.get("most_common_font", "unknown"))
        common_size = font_info.get("most_common_size", 0)
        top_fonts = ", ".join(font_info.get("top_fonts", [])[:3]) or "tidak terbaca"
        top_sizes = ", ".join(str(s) for s in font_info.get("top_sizes", [])[:3]) or "tidak terbaca"
        has_tnr = bool(font_info.get("has_times_new_roman", False))
        has_size_12 = bool(font_info.get("has_size_12", False))
        font_ok = has_tnr and has_size_12

        left_margin = float(margin_info.get("left_margin_cm", 0) or 0)
        right_margin = float(margin_info.get("right_margin_cm", 0) or 0)
        top_margin = float(margin_info.get("top_margin_cm", 0) or 0)
        bottom_margin = float(margin_info.get("bottom_margin_cm", 0) or 0)
        page_w = float(margin_info.get("page_width_cm", 0) or 0)
        page_h = float(margin_info.get("page_height_cm", 0) or 0)
        a4_ok = bool(margin_info.get("is_a4", False))
        margin_ok = (
            3.2 <= left_margin <= 4.6
            and 2.2 <= right_margin <= 3.6
            and 2.2 <= top_margin <= 4.6
            and 2.0 <= bottom_margin <= 3.8
        )
        footer_ok = bool(footer_info.get("detected", False))
        footer_sample = ", ".join(footer_info.get("sample", [])[:2]) or "tidak ditemukan"
    else:
        common_font = "DOCX local parser"
        common_size = 12
        top_fonts = "DOCX"
        top_sizes = "12"
        font_ok = True
        left_margin = right_margin = top_margin = bottom_margin = 0
        page_w = page_h = 0
        a4_ok = True
        margin_ok = True
        footer_ok = True
        footer_sample = "DOCX fallback"

    checks.extend([
        {
            "name": "Font",
            "desc": f"Font dominan: {common_font}, ukuran dominan: {common_size}pt. Font teratas: {top_fonts}. Ukuran teratas: {top_sizes}.",
            "passed": font_ok,
            "label": "Times 12" if font_ok else "Perlu Cek",
        },
        {
            "name": "Ukuran Kertas",
            "desc": f"Ukuran halaman: {page_w}cm x {page_h}cm. Target: A4.",
            "passed": a4_ok,
            "label": "A4" if a4_ok else "Bukan A4",
        },
        {
            "name": "Ukuran Margin",
            "desc": f"Kiri {left_margin}cm, kanan {right_margin}cm, atas {top_margin}cm, bawah {bottom_margin}cm. Target sekitar kiri 4cm, kanan 3cm, atas 4/3cm, bawah 3cm.",
            "passed": margin_ok,
            "label": "Sesuai" if margin_ok else "Perlu Cek",
        },
        {
            "name": "Footer / Nomor Halaman",
            "desc": f"Footer bawah halaman: {footer_sample}. Halaman dengan nomor terdeteksi: {footer_info.get('page_number_hits', 0)}.",
            "passed": footer_ok,
            "label": "Ada" if footer_ok else "Tidak Ada",
        },
    ])

    has_roman = numbering_patterns.get("has_roman_lowercase", False)
    has_arabic = numbering_patterns.get("has_arabic", False)
    has_decimal = numbering_patterns.get("has_decimal", False)
    numbering_parts = []
    if has_roman:
        numbering_parts.append("bagian awal romawi")
    if has_arabic:
        numbering_parts.append("angka Arab")
    if has_decimal:
        numbering_parts.append("subbab decimal")
    numbering_ok = has_decimal or (has_roman and has_arabic) or has_arabic
    checks.append({
        "name": "Format Penomoran",
        "desc": ", ".join(numbering_parts) if numbering_parts else "Penomoran belum terdeteksi",
        "passed": numbering_ok,
        "label": "Sesuai" if numbering_ok else "Perlu Perbaikan",
    })

    strict_items = [
        ("cover", has_cover or has_title),
        ("heading", has_heading),
        ("subheading", has_subheading),
        ("abstract", has_abstract),
        ("references", has_references),
        ("layout", has_layout),
        ("readability", readable),
        ("font", font_ok),
        ("paper", a4_ok),
        ("margin", margin_ok),
        ("footer", footer_ok),
        ("numbering", numbering_ok),
        ("page_count", page_count >= 5),
    ]
    passed_count = sum(1 for _, ok in strict_items if ok)
    total_checks = len(strict_items)
    score = round((passed_count / total_checks) * 100, 2)
    passed = passed_count == total_checks and score >= 100.0

    score_breakdown = {
        key: 100 if ok else 0 for key, ok in strict_items
    }
    score_breakdown.update({
        "passed_checks": passed_count,
        "total_checks": total_checks,
        "final_score": score,
    })

    if ocr_ready and yolo_ready:
        engine = "yolov8+ocr"
    elif ocr_ready:
        engine = "ocr-only"
    elif yolo_ready:
        engine = "yolov8-only"
    else:
        engine = "text-only"

    recommendations: List[str] = []
    if not has_heading:
        recommendations.append("Perbaiki format heading utama seperti BAB I, BAB II.")
    if not has_subheading:
        recommendations.append("Tambahkan sub-heading bernomor seperti 1.1 atau 1.2.")
    if not has_abstract:
        recommendations.append("Pastikan bagian ABSTRAK tersedia.")
    if not has_references:
        recommendations.append("Tambahkan DAFTAR PUSTAKA di akhir dokumen.")
    if not has_layout:
        recommendations.append("Periksa margin, kerapian paragraf, dan layout dokumen.")
    if not font_ok:
        recommendations.append("Gunakan font Times New Roman ukuran 12pt untuk isi dokumen.")
    if not a4_ok:
        recommendations.append("Atur ukuran kertas ke A4.")
    if not margin_ok:
        recommendations.append("Sesuaikan margin: kiri 4cm, kanan 3cm, atas 3-4cm, bawah 3cm.")
    if not footer_ok:
        recommendations.append("Tambahkan footer atau nomor halaman di bagian bawah dokumen.")
    if page_count < 5:
        recommendations.append("Periksa panjang dokumen, minimal estimasi 5 halaman.")

    title = (
        "Dokumen Sesuai Format"
        if passed
        else "Dokumen Perlu Review"
        if score >= 50
        else "Struktur Tidak Lengkap"
    )
    message = (
        "Semua komponen format terdeteksi baik."
        if passed
        else "Terdapat beberapa elemen format yang perlu perbaikan."
    )

    return {
        "can_analyze": True,
        "passed": passed,
        "summary": (
            f"Screening selesai untuk {display_type}."
            if passed
            else f"Format dokumen belum memenuhi aturan dasar untuk {display_type}."
        ),
        "message": message,
        "title": title,
        "status": "passed" if passed else "warning" if score >= 50 else "failed",
        "score": round(score, 2),
        "page_count": page_count,
        "paragraph_count": paragraph_count,
        "total_paragraphs": paragraph_count,
        "heading_count": heading_count,
        "justified_body_ratio": round(justified_ratio, 4),
        "checks": checks,
        "recommendations": recommendations,
        "engine": engine,
        "total_pages": page_count,
        "score_breakdown": score_breakdown,
        "content_stats": {
            "text_length_chars": text_length,
            "estimated_words": word_count,
            "paragraphs": paragraph_count,
            "headings": heading_count,
            "subheadings": subheading_count,
            "layout_quality": f"{justified_pct}%",
            "font": common_font,
            "font_size": common_size,
            "margin_cm": {
                "left": left_margin,
                "right": right_margin,
                "top": top_margin,
                "bottom": bottom_margin,
            },
            "footer_detected": footer_ok,
        },
        "document_type": display_type,
        "analysis_detail": {
            "cover_detected": has_cover,
            "abstract_detected": has_abstract,
            "references_detected": has_references,
            "heading_minimum_met": has_heading,
            "layout_quality_met": has_layout,
            "keywords_complete": has_keywords,
            "font_ok": font_ok,
            "paper_ok": a4_ok,
            "margin_ok": margin_ok,
            "footer_ok": footer_ok,
            "yolo_boxes": yolo_box_count,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--type", default="")
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists() or not path.is_file():
        print(
            json.dumps(
                {
                    "can_analyze": False,
                    "passed": False,
                    "summary": "File input screening tidak ditemukan.",
                    "score": 0,
                    "total_paragraphs": 0,
                    "heading_count": 0,
                    "justified_body_ratio": 0,
                    "checks": ["Pastikan file upload berhasil diterima server."],
                    "engine": "none",
                    "total_pages": 0,
                },
                ensure_ascii=True,
            )
        )
        return

    try:
        result = screen_document(path, args.type)
    except Exception as exc:
        result = {
            "can_analyze": False,
            "passed": False,
            "summary": "Terjadi kesalahan saat screening OCR/YOLOv8.",
            "score": 0,
            "total_paragraphs": 0,
            "heading_count": 0,
            "justified_body_ratio": 0,
            "checks": [f"Error: {exc}"],
            "engine": "error",
            "total_pages": 0,
        }

    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
