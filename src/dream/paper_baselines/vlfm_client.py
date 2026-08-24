from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np
import requests


@dataclass(frozen=True)
class BLIP2ITMClient:
    """Client compatible with the official VLFM BLIP2-ITM server."""

    url: str = "http://127.0.0.1:12182/blip2itm"
    timeout_sec: float = 30.0
    jpeg_quality: int = 90

    def cosine(self, image: np.ndarray, text: str) -> float:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)]
        ok, buffer = cv2.imencode(".jpg", np.asarray(image), params)
        if not ok:
            raise RuntimeError("failed to encode VLFM image")
        payload = {
            "image": base64.b64encode(buffer).decode("utf-8"),
            "txt": str(text),
        }
        response = requests.post(self.url, json=payload, timeout=float(self.timeout_sec))
        response.raise_for_status()
        body = response.json()
        if "response" not in body:
            raise RuntimeError(f"invalid BLIP2-ITM response: {body}")
        return float(body["response"])
