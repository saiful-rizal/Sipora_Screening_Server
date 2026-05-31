#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _to_int(value: str, default: int) -> int:
    try:
        return int(str(value).strip())
    except Exception:
        return default


def _to_float(value: str, default: float) -> float:
    try:
        return float(str(value).strip())
    except Exception:
        return default


def _env_or_default(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value if value else default


def _default_model_path() -> str:
    bundled = Path(__file__).with_name("models") / "yolov8n.pt"
    if bundled.exists():
        return str(bundled)
    return "yolov8n.pt"


def _normalize_checks(raw_checks: object) -> list:
    if isinstance(raw_checks, list):
        return raw_checks

    if isinstance(raw_checks, dict):
        normalized = []
        for key, value in raw_checks.items():
            if isinstance(value, dict):
                normalized.append(
                    {
                        "name": key,
                        "passed": bool(value.get("passed", False)),
                        "message": str(value.get("message", "")),
                        "source": str(value.get("source", "web-engine")),
                    }
                )
            else:
                normalized.append({"name": key, "passed": bool(value), "message": str(value)})
        return normalized

    if raw_checks is None:
        return []

    return [str(raw_checks)]


def _map_web_result(web: dict, file_type: str) -> dict:
    supported = bool(web.get("supported", True))
    score = float(web.get("score", 0) or 0)
    passed = bool(web.get("format_passed", False)) and score >= 100

    message = str(web.get("message", "")).strip()
    summary = message if message else (
        "Screening web selesai." if supported else "Format file tidak didukung untuk screening web."
    )

    return {
        "can_analyze": supported,
        "passed": passed,
        "summary": summary,
        "message": summary,
        "title": "Dokumen Sesuai Format" if passed else "Dokumen Perlu Review",
        "status": "passed" if passed else ("warning" if score >= 50 else "failed"),
        "score": round(score, 2),
        "total_paragraphs": 0,
        "paragraph_count": 0,
        "heading_count": 0,
        "justified_body_ratio": 0.0,
        "checks": _normalize_checks(web.get("checks", [])),
        "recommendations": [],
        "engine": "web-yolov8-ocr",
        "total_pages": int(web.get("pages_count", 0) or 0),
        "page_count": int(web.get("pages_count", 0) or 0),
        "score_breakdown": {
            "pass_threshold": 100,
            "detected_classes_count": len(web.get("detected_classes", []) or []),
        },
        "content_stats": {
            "ocr_text_sample": str(web.get("ocr_text_sample", ""))[:500],
            "detected_percentages": web.get("detected_percentages", []) or [],
            "document_extension": file_type,
        },
        "analysis_detail": {
            "model_used": str(web.get("model_used", "")),
            "required_classes": str(web.get("required_classes", "")),
            "detected_classes": web.get("detected_classes", []) or [],
            "raw_web_result": web,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--type", default="")
    args = parser.parse_args()

    input_file = Path(args.input)
    if not input_file.exists() or not input_file.is_file():
        print(
            json.dumps(
                {
                    "can_analyze": False,
                    "passed": False,
                    "summary": "File input screening tidak ditemukan.",
                    "message": "File input screening tidak ditemukan.",
                    "score": 0,
                    "checks": ["Pastikan file upload berhasil diterima server."],
                    "engine": "web-yolov8-ocr",
                    "total_pages": 0,
                },
                ensure_ascii=True,
            )
        )
        return

    engine_script = Path(__file__).with_name("doc_screening_yolo_ocr.py")
    if not engine_script.exists():
        print(
            json.dumps(
                {
                    "can_analyze": False,
                    "passed": False,
                    "summary": "Engine screening web tidak ditemukan di server.",
                    "message": "Engine screening web tidak ditemukan di server.",
                    "score": 0,
                    "checks": ["File doc_screening_yolo_ocr.py belum tersedia."],
                    "engine": "web-yolov8-ocr",
                    "total_pages": 0,
                },
                ensure_ascii=True,
            )
        )
        return

    suffix = input_file.suffix.lower().replace(".", "")
    with tempfile.NamedTemporaryFile(prefix="sipora_web_screen_", suffix=".json", delete=False) as tmp:
        output_json = Path(tmp.name)

    ocr_lang = _env_or_default("OCR_LANG", "eng+ind")
    model_path = _env_or_default("YOLOV8_MODEL_PATH", _default_model_path())
    required_classes = _env_or_default("DOCUMENT_SCREENING_REQUIRED_CLASSES", "heading,title,paragraph")
    allowed_fonts = _env_or_default("DOCUMENT_SCREENING_ALLOWED_FONTS", "Times New Roman,Calibri,Arial,Cambria")
    min_paragraphs = _to_int(_env_or_default("DOCUMENT_SCREENING_MIN_PARAGRAPHS", "5"), 5)
    min_section_hits = _to_int(_env_or_default("DOCUMENT_SCREENING_MIN_SECTION_HITS", "2"), 2)
    margin_min_ratio = _to_float(_env_or_default("DOCUMENT_SCREENING_MARGIN_MIN_RATIO", "0.02"), 0.02)
    max_pages = _to_int(_env_or_default("DOCUMENT_SCREENING_MAX_PAGES", "3"), 3)
    pass_score = _to_int(_env_or_default("DOCUMENT_SCREENING_PASS_SCORE", "100"), 100)
    tesseract_cmd = _env_or_default("TESSERACT_CMD", _env_or_default("DOCUMENT_SCREENING_TESSERACT_CMD", ""))

    command = [
        sys.executable,
        str(engine_script),
        "--input",
        str(input_file),
        "--output",
        str(output_json),
        "--ocr-lang",
        ocr_lang,
        "--model",
        model_path,
        "--required-classes",
        required_classes,
        "--allowed-fonts",
        allowed_fonts,
        "--min-paragraphs",
        str(min_paragraphs),
        "--min-section-hits",
        str(min_section_hits),
        "--margin-min-ratio",
        str(margin_min_ratio),
        "--max-pages",
        str(max_pages),
        "--pass-score",
        str(pass_score),
        "--tesseract-cmd",
        tesseract_cmd,
    ]

    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        with output_json.open("r", encoding="utf-8") as handle:
            web_result = json.load(handle)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "can_analyze": False,
                    "passed": False,
                    "summary": "Terjadi kesalahan saat menjalankan engine screening web.",
                    "message": f"Terjadi kesalahan saat menjalankan engine screening web: {exc}",
                    "score": 0,
                    "checks": ["Periksa instalasi dependency YOLO/OCR pada server."],
                    "engine": "web-yolov8-ocr",
                    "total_pages": 0,
                },
                ensure_ascii=True,
            )
        )
        try:
            output_json.unlink(missing_ok=True)
        except Exception:
            pass
        return

    try:
        output_json.unlink(missing_ok=True)
    except Exception:
        pass

    mapped = _map_web_result(web_result if isinstance(web_result, dict) else {}, suffix)
    print(json.dumps(mapped, ensure_ascii=True))


if __name__ == "__main__":
    main()
