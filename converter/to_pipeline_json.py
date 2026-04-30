"""
Convert DocTR/Qwen OCR results to Java StandalonePaddleIntegrator-compatible JSON.

No external template needed — generates pdf_page_info from PyMuPDF and
creates "text" elements from OCR word lines.

Expected JSON format for the Java app:
{
  "pages": [
    {
      "page_number": 1,
      "pdf_page_info": {
        "page_number": 1,
        "pdf_width": 612.0,
        "pdf_height": 792.0,
        "zoom": 2.0,
        "image_width": 1224,
        "image_height": 1584
      },
      "results": {
        "res": {
          "boxes": [
            {
              "label": "text",
              "score": 1.0,
              "coordinate": [x1, y1, x2, y2],  // image coords
              "pdf_bbox": [pdf_x1, pdf_y1, pdf_x2, pdf_y2],  // PDF coords (bottom-left origin)
              "words": [
                {"text": "Hello", "bbox": [x1,y1,x2,y2], "pdf_bbox": [px1,py1,px2,py2]}
              ]
            }
          ]
        }
      }
    }
  ]
}
"""

import json
import statistics
import re
from typing import List, Dict, Optional, Tuple
from pathlib import Path

from ocr.line_grouping import group_words_into_lines, get_line_bbox

# DocLayNet / PaddleX-style labels: higher number wins when regions overlap.
_LAYOUT_LABEL_PRIORITY = {
    "paragraph_title": 100,
    "figure_title": 96,
    "table_title": 96,
    "caption": 92,
    "title": 82,
    "header": 78,
    "footer": 78,
    "text": 55,
    "list": 55,
    "list_group": 55,
    "figure": 45,
    "image": 45,
    "table": 35,
}

_LABEL_ALIASES = {
    "section_title": "paragraph_title",
    "section_header": "paragraph_title",
    "heading": "paragraph_title",
    "table_caption": "figure_title",
    "fig_title": "figure_title",
    "figure_caption": "caption",
}


def _normalize_layout_label(raw: str) -> str:
    s = raw.strip().lower().replace(" ", "_").replace("-", "_")
    return _LABEL_ALIASES.get(s, s)


def _point_in_bbox(x: float, y: float, bbox: List[float]) -> bool:
    x0, y0, x1, y1 = bbox[0], bbox[1], bbox[2], bbox[3]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return x0 <= x <= x1 and y0 <= y <= y1


def _region_area(bbox: List[float]) -> float:
    return abs(bbox[2] - bbox[0]) * abs(bbox[3] - bbox[1])


def _pick_layout_region_for_line(
    line_bbox: List[int],
    regions: List[Dict],
) -> Optional[Dict]:
    """Choose the best layout region containing the line's center (priority, then smallest area)."""
    cx = (line_bbox[0] + line_bbox[2]) / 2.0
    cy = (line_bbox[1] + line_bbox[3]) / 2.0
    best_key: Optional[Tuple[int, float]] = None
    best_r: Optional[Dict] = None
    for r in regions:
        bbox = r.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        bb = [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
        if not _point_in_bbox(cx, cy, bb):
            continue
        label = r.get("label", "text")
        pri = _LAYOUT_LABEL_PRIORITY.get(label, 25)
        area = _region_area(bb)
        key = (pri, -1.0 / max(area, 1.0))  # smaller area wins ties
        if best_key is None or key > best_key:
            best_key = key
            best_r = r
    return best_r


def _line_label_for_java(layout_label: str) -> str:
    """Regions without line-level tag support are emitted as body paragraphs."""
    if layout_label in ("table", "list", "list_group"):
        return "text"
    if layout_label in ("figure", "image", "header_image", "footer_image", "seal"):
        return "text"
    return layout_label


def load_layout_json(layout_path: Optional[str]) -> Optional[Dict[int, List[Dict]]]:
    """
    Load optional layout JSON (same coordinate space as DocTR: rendered page image, DPI 300, top-left origin).

    Supported shapes:
      { "pages": [ { "page_number": 1, "regions": [ {"label": "paragraph_title", "bbox": [x0,y0,x1,y1]} ] } ] }
      { "pages": [ { "page_number": 1, "boxes": [ ... ] } ] }  # same entries as pipeline boxes
      { "pages": [ { "page_number": 1, "results": { "res": { "boxes": [...] } } } ] }

    Each region may include optional \"heading_level\": \"H2\".
    """
    if not layout_path:
        return None
    p = Path(layout_path)
    if not p.is_file():
        return None
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    out: Dict[int, List[Dict]] = {}
    pages = data.get("pages")
    if not isinstance(pages, list):
        return None
    for page in pages:
        if not isinstance(page, dict):
            continue
        pn = int(page.get("page_number", 0))
        if pn < 1:
            continue
        raw_list = page.get("regions")
        if raw_list is None:
            raw_list = page.get("boxes")
        if raw_list is None:
            res = page.get("results") or {}
            r2 = res.get("res") if isinstance(res, dict) else None
            if isinstance(r2, dict):
                raw_list = r2.get("boxes")
        if not isinstance(raw_list, list):
            continue
        regions: List[Dict] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            raw_label = item.get("label")
            if raw_label is None:
                continue
            label = _normalize_layout_label(str(raw_label))
            bbox = item.get("bbox")
            if bbox is None and item.get("coordinate") is not None:
                bbox = item.get("coordinate")
            if not bbox or len(bbox) < 4:
                continue
            entry: Dict = {
                "label": label,
                "bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
            }
            hl = item.get("heading_level")
            if hl:
                entry["heading_level"] = str(hl).upper()
            regions.append(entry)
        if regions:
            out[pn] = regions
    return out or None


def _line_height_px(line_bbox: List[int]) -> float:
    return float(line_bbox[3] - line_bbox[1])


def _classify_line_for_structure(
    line_words: List[Dict],
    line_bbox: List[int],
    line_index: int,
    median_line_height: float,
) -> Tuple[str, Optional[str]]:
    """
    Heuristic OCR-only layout: taller / shorter lines than body text → heading candidates.

    Emits paragraph_title + heading_level so the Java integrator maps to H1–H6 for
    screen-reader section navigation. Everything else stays label \"text\" (paragraph).
    """
    if not line_words or median_line_height <= 0:
        return "text", None

    h = _line_height_px(line_bbox)
    text = " ".join(w.get("text", "") for w in line_words).strip()
    n_words = len(line_words)
    n_chars = len(text)

    ratio = h / median_line_height
    # Body lines rarely exceed ~1.35× median; titles often do (larger print)
    tall = ratio >= 1.28
    very_tall = ratio >= 1.52
    short_phrase = n_words <= 14 and n_chars <= 120
    very_short = n_words <= 8 and n_chars <= 72
    letters = re.sub(r"[^A-Za-z]", "", text)
    mostly_caps = (
        len(letters) >= 3
        and letters.isupper()
    )

    if very_tall and short_phrase:
        level = "H1" if line_index == 0 and very_short else "H2"
        return "paragraph_title", level
    if tall and very_short and (mostly_caps or n_words <= 6):
        return "paragraph_title", "H2"
    # First line on page: modestly larger type (common report titles)
    if line_index == 0 and ratio >= 1.18 and short_phrase and n_words <= 10:
        return "paragraph_title", "H1"

    return "text", None


def get_pdf_page_info(pdf_path: str, zoom: float = 2.0) -> List[Dict]:
    """
    Extract page dimensions from a PDF using PyMuPDF.
    Returns list of pdf_page_info dicts (one per page).
    """
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    pages_info = []
    for i, page in enumerate(doc):
        rect = page.rect
        pdf_w = rect.width
        pdf_h = rect.height
        pages_info.append({
            "page_number": i + 1,
            "pdf_width": round(pdf_w, 2),
            "pdf_height": round(pdf_h, 2),
            "zoom": zoom,
            "image_width": int(pdf_w * zoom),
            "image_height": int(pdf_h * zoom),
        })
    doc.close()
    return pages_info


def image_bbox_to_pdf_bbox(bbox: List[int], pdf_page_info: Dict, dpi: int = 300) -> List[float]:
    """
    Convert image pixel bbox (DPI=300, top-left origin) to PDF coordinates (bottom-left origin).

    The DocTR images are rendered at DPI=300.
    The Java app expects PDF coordinates where:
      - x increases left-to-right (same as image)
      - y increases bottom-to-top (OPPOSITE of image)
      - 1 PDF point = 1/72 inch

    Scale factor: DPI=300 means 300px = 1 inch = 72 PDF points
    So: pdf_coord = pixel_coord * (72 / DPI)
    """
    scale = 72.0 / dpi
    pdf_height = pdf_page_info["pdf_height"]

    x_min, y_min, x_max, y_max = bbox

    pdf_x_min = x_min * scale
    pdf_x_max = x_max * scale
    # Y-flip: PDF origin is bottom-left
    pdf_y_min = pdf_height - (y_max * scale)
    pdf_y_max = pdf_height - (y_min * scale)

    return [round(pdf_x_min, 2), round(pdf_y_min, 2), round(pdf_x_max, 2), round(pdf_y_max, 2)]


def scale_bbox_to_zoom(bbox: List[int], dpi: int = 300, zoom: float = 2.0) -> List[int]:
    """
    Scale bbox from DPI=300 image space to zoom=2.0 image space.
    The Java app uses zoom-based image coordinates (zoom * 72 DPI = 144 DPI).
    DocTR uses DPI=300.
    Scale factor: (zoom * 72) / DPI = (2.0 * 72) / 300 = 0.48
    """
    scale = (zoom * 72.0) / dpi
    return [int(bbox[0] * scale), int(bbox[1] * scale), int(bbox[2] * scale), int(bbox[3] * scale)]


def build_pipeline_json(
    pdf_path: str,
    ocr_pages: List[Dict],
    page_numbers: List[int],
    dpi: int = 300,
    zoom: float = 2.0,
    y_tolerance: int = 15,
    layout_by_page: Optional[Dict[int, List[Dict]]] = None,
    layout_detector: Optional[str] = None,
) -> Dict:
    """
    Build Java-compatible pipeline JSON from OCR results.

    Args:
        pdf_path: Path to the original PDF (for page dimensions)
        ocr_pages: List of page OCR results from doctr_ocr.run_doctr()
                   Each has: image_width, image_height, words: [{text, confidence, bbox}]
        page_numbers: 1-based page numbers corresponding to ocr_pages
        dpi: DPI used when rendering images for DocTR
        zoom: Zoom factor for the Java app coordinate system
        y_tolerance: Pixel tolerance for line grouping
        layout_by_page: Optional map page_number → layout regions (see load_layout_json)
        layout_detector: metadata string, e.g. \"external_json\", \"paddleocr\", or None to infer
    """
    all_page_info = get_pdf_page_info(pdf_path, zoom=zoom)

    pages = []
    for i, (ocr_page, page_num) in enumerate(zip(ocr_pages, page_numbers)):
        page_info = all_page_info[page_num - 1]
        words = ocr_page["words"]

        # Group words into lines → each line becomes a paragraph or heading element
        lines = group_words_into_lines(words, y_tolerance=y_tolerance)

        heights = [_line_height_px(get_line_bbox(lw)) for lw in lines if lw]
        median_h = statistics.median(heights) if heights else 1.0

        page_regions = (layout_by_page or {}).get(page_num)

        boxes = []
        for line_index, line_words in enumerate(lines):
            line_bbox = get_line_bbox(line_words)
            line_text = " ".join(w["text"] for w in line_words)

            label, heading_level = _classify_line_for_structure(
                line_words, line_bbox, line_index, median_h
            )

            if page_regions:
                picked = _pick_layout_region_for_line(line_bbox, page_regions)
                if picked:
                    layout_label = picked["label"]
                    label = _line_label_for_java(layout_label)
                    if layout_label == "paragraph_title":
                        heading_level = picked.get("heading_level") or heading_level or "H2"
                    elif layout_label in ("figure_title", "table_title", "caption"):
                        heading_level = None
                    elif layout_label == "text":
                        heading_level = None
                    elif layout_label == "table":
                        heading_level = None

            # Convert line bbox
            coordinate = scale_bbox_to_zoom(line_bbox, dpi=dpi, zoom=zoom)
            pdf_bbox = image_bbox_to_pdf_bbox(line_bbox, page_info, dpi=dpi)

            # Convert each word
            word_list = []
            for w in line_words:
                w_coord = scale_bbox_to_zoom(w["bbox"], dpi=dpi, zoom=zoom)
                w_pdf = image_bbox_to_pdf_bbox(w["bbox"], page_info, dpi=dpi)
                word_list.append({
                    "text": w["text"],
                    "bbox": w_coord,
                    "bbox_2d": w_coord,
                    "pdf_bbox": w_pdf,
                    "source": "doctr_qwen",
                    "angle": w.get("angle", 0),
                })

            box = {
                "label": label,
                "score": 1.0,
                "coordinate": coordinate,
                "pdf_bbox": pdf_bbox,
                "text": line_text,
                "words": word_list,
            }
            if heading_level:
                box["heading_level"] = heading_level
            boxes.append(box)

        pages.append({
            "page_number": page_num,
            "pdf_page_info": page_info,
            "results": {
                "res": {
                    "boxes": boxes,
                }
            },
        })

    if layout_detector is None:
        layout_detector = "external_json" if layout_by_page else "none"
    return {
        "metadata": {
            "pipeline_version": "pdf-native-ocr-1.0",
            "layout_detector": layout_detector,
            "ocr_method": "doctr_qwen_hybrid",
        },
        "pages": pages,
    }


def save_pipeline_json(data: Dict, output_path: str):
    """Save pipeline JSON to file."""
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved pipeline JSON: {output_path}")
