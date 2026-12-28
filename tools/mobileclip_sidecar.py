"""Loopback-only MobileCLIP-S0 image embedding sidecar for Hana.

Install the official Apple ml-mobileclip package and PyTorch separately, then
set HANA_MOBILECLIP_CHECKPOINT to a locally downloaded MobileCLIP-S0 checkpoint.
This process never downloads weights and never binds to a non-loopback address.
"""

from __future__ import annotations

import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mobileclip
import torch
from PIL import Image, UnidentifiedImageError


CHECKPOINT = Path(os.environ.get("HANA_MOBILECLIP_CHECKPOINT", "models/MobileCLIP-S0.pt"))
HOST = "127.0.0.1"
PORT = int(os.environ.get("HANA_MOBILECLIP_PORT", "8099"))
MAX_BYTES = 16 * 1024 * 1024
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if not CHECKPOINT.is_file():
    raise SystemExit(
        "MobileCLIP-S0 checkpoint not found. Set HANA_MOBILECLIP_CHECKPOINT "
        f"to the downloaded checkpoint file (looked for: {CHECKPOINT.resolve()})."
    )

model, _, preprocess = mobileclip.create_model_and_transforms(
    "mobileclip_s0", pretrained=str(CHECKPOINT)
)
tokenizer = mobileclip.get_tokenizer("mobileclip_s0")
model = model.to(DEVICE)
model.eval()


class Handler(BaseHTTPRequestHandler):
    server_version = "HanaMobileCLIP/1.0"

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/health":
            self._json(404, {"error": "not_found"})
            return
        self._json(
            200,
            {
                "ready": True,
                "model": "MobileCLIP-S0",
                "embedding_dim": 512,
                "device": DEVICE,
                "checkpoint": CHECKPOINT.name,
                "privacy": "local_only",
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/text-embed":
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": "invalid_content_length"})
                return
            if length <= 0 or length > 64 * 1024:
                self._json(413, {"error": "text_payload_out_of_range"})
                return
            try:
                payload = json.loads(self.rfile.read(length))
                texts = payload.get("texts") if isinstance(payload, dict) else None
                if not isinstance(texts, list) or not 1 <= len(texts) <= 64:
                    self._json(400, {"error": "texts_must_contain_1_to_64_strings"})
                    return
                if any(not isinstance(text, str) or not text.strip() or len(text) > 500 for text in texts):
                    self._json(400, {"error": "each_text_must_contain_1_to_500_characters"})
                    return
                tokens = tokenizer(texts).to(DEVICE)
                with torch.inference_mode():
                    features = model.encode_text(tokens).float()
                    features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                vectors = features.cpu().tolist()
                if any(len(vector) != 512 for vector in vectors):
                    self._json(500, {"error": "unexpected_embedding_dimension"})
                    return
                self._json(200, {"model": "MobileCLIP-S0", "embeddings": vectors})
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
                self._json(400, {"error": f"invalid_text_payload: {error}"})
            except Exception as error:
                self._json(500, {"error": f"text_inference_failed: {type(error).__name__}"})
            return
        if self.path != "/embed":
            self._json(404, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "invalid_content_length"})
            return
        if length <= 0 or length > MAX_BYTES:
            self._json(413, {"error": "image_size_out_of_range"})
            return
        raw = self.rfile.read(length)
        if len(raw) != length:
            self._json(400, {"error": "incomplete_image_body"})
            return
        try:
            with Image.open(io.BytesIO(raw)) as source:
                image = source.convert("RGB")
            tensor = preprocess(image).unsqueeze(0).to(DEVICE)
            with torch.inference_mode():
                features = model.encode_image(tensor).float()
                features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            vector = features[0].cpu().tolist()
            if len(vector) != 512:
                self._json(500, {"error": "unexpected_embedding_dimension", "dimension": len(vector)})
                return
            self._json(200, {"model": "MobileCLIP-S0", "embedding": vector})
        except (UnidentifiedImageError, OSError, ValueError) as error:
            self._json(400, {"error": f"invalid_image: {error}"})
        except Exception as error:  # model/runtime failure, no payload is logged
            self._json(500, {"error": f"inference_failed: {type(error).__name__}"})

    def log_message(self, _format: str, *_args) -> None:
        # Do not log request bodies, image names, or user prompts.
        return


if __name__ == "__main__":
    print(f"Hana MobileCLIP-S0 sidecar listening on http://{HOST}:{PORT} ({DEVICE})")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
