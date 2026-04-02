"""
utils.py — Drawing & Statistics Utilities
Handles bounding box rendering, color mapping, and summary computation.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ─── Severity Color Map ───────────────────────────────────────────────────────
SEVERITY_COLORS = {
    "Low":    (74,  222, 128),   # Green
    "Medium": (251, 146,  60),   # Orange
    "High":   (248, 113, 113),   # Red
}

SEVERITY_BG = {
    "Low":    (5,  46,  22),
    "Medium": (28, 25,  23),
    "High":   (31,  0,   0),
}


def severity_color(severity: str) -> tuple:
    return SEVERITY_COLORS.get(severity, (148, 163, 184))


def draw_results(image: Image.Image, detections: list) -> Image.Image:
    """
    Draw bounding boxes and severity labels on the image.

    Args:
        image: PIL Image (will be modified)
        detections: list of detection dicts from PotholeDetector

    Returns:
        Annotated PIL Image
    """
    if not detections:
        return image

    draw = ImageDraw.Draw(image, "RGBA")
    img_w, img_h = image.size

    # Try to load a font; fall back to default
    try:
        font_label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 13)
        font_id    = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 11)
    except Exception:
        font_label = ImageFont.load_default()
        font_id    = font_label

    for i, det in enumerate(detections):
        x, y, w, h = det["bbox"]
        sev   = det["severity"]
        conf  = det["confidence"]
        score = det["severity_score"]
        color = severity_color(sev)
        alpha = 180

        # ── Filled translucent box ───────────────────────────────────
        draw.rectangle(
            [x, y, x + w, y + h],
            fill=(*SEVERITY_BG.get(sev, (30, 30, 30)), 80),
            outline=(*color, 230),
            width=2
        )

        # ── Corner accents ───────────────────────────────────────────
        corner_len = min(16, w // 4, h // 4)
        cw = 3
        # Top-left
        draw.line([(x, y), (x + corner_len, y)], fill=color, width=cw)
        draw.line([(x, y), (x, y + corner_len)], fill=color, width=cw)
        # Top-right
        draw.line([(x + w, y), (x + w - corner_len, y)], fill=color, width=cw)
        draw.line([(x + w, y), (x + w, y + corner_len)], fill=color, width=cw)
        # Bottom-left
        draw.line([(x, y + h), (x + corner_len, y + h)], fill=color, width=cw)
        draw.line([(x, y + h), (x, y + h - corner_len)], fill=color, width=cw)
        # Bottom-right
        draw.line([(x + w, y + h), (x + w - corner_len, y + h)], fill=color, width=cw)
        draw.line([(x + w, y + h), (x + w, y + h - corner_len)], fill=color, width=cw)

        # ── Label tag ────────────────────────────────────────────────
        label = f"#{i+1} {sev.upper()}  {conf:.0%}  Score:{score}"
        text_w = len(label) * 7
        text_h = 18
        tag_y = max(0, y - text_h - 2)

        draw.rectangle(
            [x, tag_y, x + text_w + 8, tag_y + text_h],
            fill=(*color, 230)
        )
        draw.text(
            (x + 4, tag_y + 2),
            label,
            fill=(10, 10, 10),
            font=font_label
        )

    return image


def get_summary_stats(detections: list) -> dict:
    """
    Compute summary statistics from a list of detections.

    Returns:
        dict with count, dominant_severity, avg_confidence,
              avg_severity_score, total_damaged_area_px
    """
    if not detections:
        return {
            "count": 0,
            "dominant_severity": "None",
            "avg_confidence": 0.0,
            "avg_severity_score": 0.0,
            "total_damaged_area_px": 0,
        }

    count = len(detections)
    severities = [d["severity"] for d in detections]
    confidences = [d["confidence"] for d in detections]
    scores = [d["severity_score"] for d in detections]
    areas = [d.get("area_px", d["bbox"][2] * d["bbox"][3]) for d in detections]

    # Dominant severity: priority High > Medium > Low
    if "High" in severities:
        dominant = "High"
    elif "Medium" in severities:
        dominant = "Medium"
    else:
        dominant = "Low"

    return {
        "count": count,
        "dominant_severity": dominant,
        "avg_confidence": round(sum(confidences) / count, 3),
        "avg_severity_score": round(sum(scores) / count, 1),
        "total_damaged_area_px": sum(areas),
        "severity_counts": {
            "Low":    severities.count("Low"),
            "Medium": severities.count("Medium"),
            "High":   severities.count("High"),
        }
    }


def road_health_score(detections: list) -> int:
    """
    Compute a 0-100 road health score.
    100 = perfect road, 0 = severely damaged.
    """
    if not detections:
        return 100

    sev_counts = {"Low": 0, "Medium": 0, "High": 0}
    for d in detections:
        sev_counts[d["severity"]] += 1

    penalty = (
        sev_counts["High"]   * 20 +
        sev_counts["Medium"] * 10 +
        sev_counts["Low"]    *  5
    )
    return max(0, 100 - penalty)