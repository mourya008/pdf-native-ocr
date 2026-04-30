"""
Optional document layout regions via PaddleOCR PP-Structure / layout detection.

Produces the same structure as converter.to_pipeline_json.load_layout_json:
  page_number -> [ {"label": str, "bbox": [x0,y0,x1,y1], optional "heading_level": "H2"}, ... ]

Coordinates are in rendered page pixels (top-left origin), matching DocTR / PyMuPDF DPI render.

Supports:
  - PaddleOCR 3.x: LayoutDetection (PaddleX-backed, layout-only — preferred)
  - PaddleOCR 2.x: LayoutPredictor (layout weights only); PPStructure fallback if import fails

Install (CPU example):
  pip install paddlepaddle paddleocr
See: https://github.com/PaddlePaddle/PaddleOCR
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from PIL import Image

# (our pipeline label, optional heading_level for paragraph_title / doc_title)
_PADDLE_LABEL_MAP: Dict[str, Tuple[str, Optional[str]]] = {
    "doc_title": ("paragraph_title", "H1"),
    "paragraph_title": ("paragraph_title", "H2"),
    "title": ("paragraph_title", "H2"),
    "figure_title": ("figure_title", None),
    "table_title": ("figure_title", None),
    "chart_title": ("figure_title", None),
    "caption": ("caption", None),
    "figure_caption": ("caption", None),
    "table_caption": ("figure_title", None),
    "text": ("text", None),
    "table": ("table", None),
    "image": ("figure", None),
    "figure": ("figure", None),
    "header": ("header", None),
    "header_image": ("header", None),
    "footer": ("footer", None),
    "footer_image": ("footer", None),
    "reference": ("text", None),
    "reference_content": ("text", None),
    "abstract": ("text", None),
    "content": ("text", None),
    "algorithm": ("text", None),
    "formula": ("text", None),
    "formula_number": ("text", None),
    "seal": ("figure", None),
    "chart": ("figure", None),
    "vision_footnote": ("text", None),
    "footnote": ("text", None),
    "number": ("text", None),
}


def _normalize_paddle_label(raw: str) -> str:
    return raw.strip().lower().replace(" ", "_")


def _bbox_to_xyxy(bbox: Any) -> Optional[List[int]]:
    if bbox is None:
        return None
    if isinstance(bbox, np.ndarray):
        bbox = bbox.tolist()
    if len(bbox) >= 4 and isinstance(bbox[0], (int, float)):
        x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]
    if len(bbox) >= 4 and isinstance(bbox[0], (list, tuple)):
        xs = [float(p[0]) for p in bbox]
        ys = [float(p[1]) for p in bbox]
        return [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]
    return None


def _map_paddle_box(box: dict, score_threshold: float) -> Optional[dict]:
    score = float(box.get("score", 1.0))
    if score < score_threshold:
        return None
    raw = box.get("label") or box.get("type") or ""
    key = _normalize_paddle_label(str(raw))
    mapped = _PADDLE_LABEL_MAP.get(key)
    if mapped is None:
        mapped = (key if key else "text", None)
    our_label, heading_level = mapped
    coord = box.get("coordinate") or box.get("bbox")
    xyxy = _bbox_to_xyxy(coord)
    if not xyxy:
        return None
    out = {"label": our_label, "bbox": [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])]}
    if heading_level:
        out["heading_level"] = heading_level
    return out


def _parse_layout_result_object(res: Any, score_threshold: float) -> List[dict]:
    """Extract boxes from PaddleX / PP-Structure result wrapper or dict."""
    regions: List[dict] = []
    data = res
    if hasattr(res, "json") and callable(res.json):
        try:
            data = res.json()
        except Exception:
            data = res
    if hasattr(res, "res"):
        inner = getattr(res, "res")
        if isinstance(inner, dict):
            data = inner
    if isinstance(data, dict):
        layout = data.get("layout_det_res") or data.get("layout") or data
        if isinstance(layout, dict):
            boxes = layout.get("boxes") or layout.get("dt_polys")
        else:
            boxes = None
        if boxes is None:
            boxes = data.get("boxes")
    else:
        boxes = None
    if not isinstance(boxes, list):
        return regions
    for box in boxes:
        if not isinstance(box, dict):
            continue
        m = _map_paddle_box(box, score_threshold)
        if m:
            regions.append(m)
    return regions


def _run_layout_detection_v3(
    images: List[Image.Image],
    page_numbers: List[int],
    device: str,
    score_threshold: float,
) -> Dict[int, List[Dict]]:
    from paddleocr import LayoutDetection

    model = LayoutDetection(device=device)
    out: Dict[int, List[Dict]] = {}
    tmpdir = tempfile.mkdtemp(prefix="paddle_layout_v3_")
    try:
        for img, pn in zip(images, page_numbers):
            regions: List[dict] = []
            arr = np.asarray(img.convert("RGB"))
            raw = None
            try:
                raw = model.predict(input=arr)
            except Exception:
                path = str(Path(tmpdir) / f"p{pn}.png")
                img.save(path, format="PNG")
                raw = model.predict(input=path)
            if raw is not None:
                if isinstance(raw, (list, tuple)):
                    for item in raw:
                        regions.extend(_parse_layout_result_object(item, score_threshold))
                else:
                    regions = _parse_layout_result_object(raw, score_threshold)
            out[pn] = regions
    finally:
        for p in Path(tmpdir).glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            Path(tmpdir).rmdir()
        except OSError:
            pass
    return out


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    rgb = np.asarray(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _build_layout_only_params(
    *,
    use_gpu: bool,
    lang: str,
    score_threshold: float,
):
    """
    Args namespace for LayoutPredictor only: downloads layout weights, not det/rec/table/formula.
    Mirrors PPStructure layout setup without running StructureSystem's full model init.
    """
    import paddleocr
    from paddleocr.paddleocr import (
        BASE_DIR,
        check_gpu,
        get_model_config,
        parse_args,
        parse_lang,
    )
    from ppocr.utils.network import confirm_model_dir_url, maybe_download

    params = parse_args(mMain=False)
    params.__dict__.update(
        show_log=False,
        use_gpu=check_gpu(use_gpu),
        mode="structure",
        lang=lang,
        layout=True,
        table=False,
        ocr=False,
        formula=False,
        layout_score_threshold=score_threshold,
    )
    lang_parsed, _det_lang = parse_lang(params.lang)
    layout_model_config = get_model_config(
        "STRUCTURE", params.structure_version, "layout", lang_parsed
    )
    params.layout_model_dir, layout_url = confirm_model_dir_url(
        params.layout_model_dir,
        os.path.join(BASE_DIR, "whl", "layout"),
        layout_model_config["url"],
    )
    if not params.use_onnx:
        maybe_download(params.layout_model_dir, layout_url)
    if params.layout_dict_path is None:
        params.layout_dict_path = str(
            Path(paddleocr.__file__).parent / layout_model_config["dict_path"]
        )
    return params


def _run_layout_predictor_v2(
    images: List[Image.Image],
    page_numbers: List[int],
    use_gpu: bool,
    score_threshold: float,
    lang: str,
) -> Dict[int, List[Dict]]:
    """PaddleOCR 2.x: PicoDet layout only (no OCR / table / formula in StructureSystem)."""
    from paddleocr.ppstructure.layout.predict_layout import LayoutPredictor

    params = _build_layout_only_params(
        use_gpu=use_gpu, lang=lang, score_threshold=score_threshold
    )
    predictor = LayoutPredictor(params)
    out: Dict[int, List[Dict]] = {}
    for img, pn in zip(images, page_numbers):
        bgr = _pil_to_bgr(img)
        layout_res, _elapse = predictor(bgr)
        regions: List[dict] = []
        if layout_res:
            for region in layout_res:
                if not isinstance(region, dict):
                    continue
                box = {
                    "label": str(region.get("label") or region.get("type") or "text"),
                    "score": float(region.get("score", 1.0)),
                    "bbox": region.get("bbox"),
                }
                m = _map_paddle_box(box, score_threshold)
                if m:
                    regions.append(m)
        out[pn] = regions
    return out


def _run_pp_structure_v2(
    images: List[Image.Image],
    page_numbers: List[int],
    use_gpu: bool,
    score_threshold: float,
    lang: str,
) -> Dict[int, List[Dict]]:
    """Fallback: full PPStructure class (still downloads all structure weights in its __init__)."""
    from paddleocr import PPStructure

    # PPStructure.__init__ is **kwargs-only; inspect.signature would miss layout/ocr/table.
    engine = PPStructure(
        show_log=False,
        use_gpu=use_gpu,
        lang=lang,
        layout=True,
        table=False,
        ocr=False,
        formula=False,
        layout_score_threshold=score_threshold,
    )
    out: Dict[int, List[Dict]] = {}
    for img, pn in zip(images, page_numbers):
        bgr = _pil_to_bgr(img)
        result = engine(bgr)
        regions: List[dict] = []
        if not result:
            out[pn] = regions
            continue
        for item in result:
            if not isinstance(item, dict):
                continue
            raw_type = item.get("type") or item.get("label") or "text"
            box = {
                "label": str(raw_type),
                "score": float(item.get("score", 1.0)),
                "bbox": item.get("bbox"),
            }
            m = _map_paddle_box(box, score_threshold)
            if m:
                regions.append(m)
        out[pn] = regions
    return out


def is_paddle_layout_available() -> bool:
    try:
        import paddleocr  # noqa: F401
    except ImportError:
        return False
    try:
        from paddleocr import LayoutDetection  # noqa: F401
        return True
    except ImportError:
        pass
    try:
        from paddleocr import PPStructure  # noqa: F401
        return True
    except ImportError:
        return False


def run_paddle_layout(
    images: List[Image.Image],
    page_numbers: List[int],
    *,
    device: str = "cpu",
    score_threshold: float = 0.5,
    lang: Optional[str] = None,
) -> Dict[int, List[Dict]]:
    """
    Run Paddle layout on rendered page images.

    Args:
        images: PIL images (same as DocTR input, e.g. DPI 300 render).
        page_numbers: 1-based page indices parallel to images.
        device: 'cpu' or 'gpu' for PaddleOCR 3.x LayoutDetection.
        score_threshold: drop layout boxes below this confidence.
        lang: Paddle layout dictionary (e.g. en / ch). Default: env PADDLE_LAYOUT_LANG or "en".
    """
    if len(images) != len(page_numbers):
        raise ValueError("images and page_numbers length mismatch")

    use_gpu = device.lower() in ("gpu", "cuda")
    layout_lang = lang or os.getenv("PADDLE_LAYOUT_LANG", "en")

    try:
        from paddleocr import LayoutDetection  # noqa: F401
    except ImportError:
        LayoutDetection = None  # type: ignore

    if LayoutDetection is not None:
        return _run_layout_detection_v3(images, page_numbers, device, score_threshold)

    try:
        return _run_layout_predictor_v2(
            images, page_numbers, use_gpu, score_threshold, layout_lang
        )
    except ImportError:
        try:
            return _run_pp_structure_v2(
                images, page_numbers, use_gpu, score_threshold, layout_lang
            )
        except ImportError as e:
            raise ImportError(
                "Paddle layout requires paddlepaddle and paddleocr "
                "(PaddleOCR 3.x LayoutDetection or 2.x PPStructure). "
                "Install: pip install paddlepaddle paddleocr"
            ) from e
