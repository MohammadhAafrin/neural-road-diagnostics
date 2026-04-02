"""
detector.py — Pothole Detection Engine
Uses Claude Vision API (claude-opus-4-5) to detect potholes,
then returns structured bounding boxes + severity scores.
"""

import anthropic # pyright: ignore[reportMissingImports]
import base64
import json
import re
import io
import numpy as np
from PIL import Image


DETECTION_PROMPT = """You are an expert road damage detection AI. Analyze this road image carefully.

Detect ALL potholes, cracks, road damage, and surface deterioration.

For EACH detected pothole or damaged area, provide:
1. Bounding box: [x, y, width, height] in pixels (top-left origin)
2. Severity: "Low" | "Medium" | "High"
   - Low: Surface discoloration, hairline cracks, minor surface wear
   - Medium: Visible cracks, shallow depression, moderate damage
   - High: Deep pothole, large depression, structural damage
3. Confidence: float 0.0-1.0
4. Description: brief 1-line note

Respond ONLY with valid JSON in this exact format:
{
  "detections": [
    {
      "bbox": [x, y, width, height],
      "severity": "Low|Medium|High",
      "confidence": 0.85,
      "description": "Brief description"
    }
  ],
  "overall_assessment": "One paragraph road condition summary with repair recommendations.",
  "road_condition": "Good|Fair|Poor|Critical"
}

If no potholes detected, return empty detections array.
Be precise with bounding boxes relative to actual image dimensions."""


class PotholeDetector:
    def __init__(self, api_key: str, confidence_threshold: float = 0.4, min_area: int = 1500):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.confidence_threshold = confidence_threshold
        self.min_area = min_area

    def _encode_image(self, image: Image.Image) -> tuple[str, str]:
        """Convert PIL Image to base64 for Claude API."""
        # Resize if too large (max 1568px on longest side for efficiency)
        max_dim = 1568
        w, h = image.size
        if max(w, h) > max_dim:
            ratio = max_dim / max(w, h)
            image = image.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        encoded = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
        return encoded, "image/jpeg"

    def _parse_response(self, text: str) -> dict:
        """Safely extract JSON from Claude response."""
        # Try direct parse
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        # Extract JSON block
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        # Fallback
        return {"detections": [], "overall_assessment": text, "road_condition": "Unknown"}

    def _validate_bbox(self, bbox: list, img_w: int, img_h: int) -> list:
        """Clamp bounding box to image dimensions."""
        x, y, w, h = bbox
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))
        return [int(x), int(y), int(w), int(h)]

    def _compute_severity_score(self, detection: dict) -> float:
        """Convert severity label + confidence to a 0-100 numeric score."""
        base = {"Low": 25, "Medium": 55, "High": 85}.get(detection.get("severity", "Low"), 25)
        conf = detection.get("confidence", 0.5)
        area_bonus = min(10, (detection["bbox"][2] * detection["bbox"][3]) / 5000)
        return round(min(100, base * conf + area_bonus), 1)

    def analyze(self, image: Image.Image) -> dict:
        """
        Run full pothole detection pipeline.

        Returns:
          {
            "detections": [...],   # filtered, validated detections
            "llm_assessment": str, # road condition summary
            "road_condition": str,
            "image_size": [w, h]
          }
        """
        img_w, img_h = image.size
        encoded, media_type = self._encode_image(image)

        # ── Claude Vision Call ──────────────────────────────────────────
        message = self.client.messages.create(
            model="claude-opus-4-5",
            max_tokens=2000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": encoded,
                            },
                        },
                        {
                            "type": "text",
                            "text": DETECTION_PROMPT
                        }
                    ],
                }
            ],
        )

        raw_text = message.content[0].text
        parsed = self._parse_response(raw_text)

        # ── Post-process detections ─────────────────────────────────────
        detections = []
        for det in parsed.get("detections", []):
            # Validate required fields
            if "bbox" not in det or len(det["bbox"]) != 4:
                continue

            bbox = self._validate_bbox(det["bbox"], img_w, img_h)
            area = bbox[2] * bbox[3]

            # Filter by area and confidence
            conf = float(det.get("confidence", 0.5))
            if area < self.min_area or conf < self.confidence_threshold:
                continue

            severity = det.get("severity", "Low")
            if severity not in ("Low", "Medium", "High"):
                severity = "Low"

            detections.append({
                "bbox": bbox,
                "severity": severity,
                "confidence": round(conf, 3),
                "severity_score": self._compute_severity_score({**det, "bbox": bbox}),
                "description": det.get("description", "Road damage detected"),
                "area_px": area,
            })

        # Sort by severity score descending
        detections.sort(key=lambda d: d["severity_score"], reverse=True)

        return {
            "detections": detections,
            "llm_assessment": parsed.get("overall_assessment", "Analysis complete."),
            "road_condition": parsed.get("road_condition", "Unknown"),
            "image_size": [img_w, img_h],
        }