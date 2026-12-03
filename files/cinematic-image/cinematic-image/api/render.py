import dataclasses
import io
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from config import Config


MAX_UPLOAD_BYTES = 3 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
FRAME_COUNT = 10
PREVIEW_SIZE = (320, 426)
IMAGE_SUFFIXES = {"image/png": ".png", "image/jpeg": ".jpg"}


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self._send_json(404, {"error": "Not found."})
            return

        page_path = Path(__file__).resolve().parents[1] / "public" / "index.html"
        body = page_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/render":
            self._send_json(404, {"error": "Not found."})
            return

        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].lower()
        if content_type not in IMAGE_SUFFIXES:
            self._send_json(415, {"error": "Upload a PNG or JPEG image."})
            return

        content_length = self.headers.get("Content-Length")
        try:
            upload_size = int(content_length) if content_length is not None else 0
        except ValueError:
            self._send_json(400, {"error": "Invalid upload size."})
            return

        if upload_size <= 0:
            self._send_json(400, {"error": "Choose an image to render."})
            return
        if upload_size > MAX_UPLOAD_BYTES:
            self._send_json(413, {"error": "Images must be 3 MB or smaller."})
            return

        image_bytes = self.rfile.read(upload_size)
        if len(image_bytes) != upload_size:
            self._send_json(400, {"error": "The image upload was incomplete."})
            return

        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.format not in ("PNG", "JPEG"):
                    self._send_json(415, {"error": "Upload a PNG or JPEG image."})
                    return
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    self._send_json(413, {"error": "Image dimensions are too large."})
                    return
                image.verify()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            self._send_json(400, {"error": "The uploaded file is not a valid image."})
            return

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = os.path.join(temp_dir, "upload" + IMAGE_SUFFIXES[content_type])
            with open(image_path, "wb") as image_file:
                image_file.write(image_bytes)

            config = dataclasses.replace(
                Config(),
                image_path=image_path,
                resolution=PREVIEW_SIZE,
                max_image_side=512,
                duration=8.0,
            )
            from main import build_ascii_scene

            try:
                renderer, animation = build_ascii_scene(config)
            except ValueError as error:
                self._send_json(422, {"error": str(error)})
                return

            frames = []
            for index in range(FRAME_COUNT):
                time = animation.total * index / (FRAME_COUNT - 1)
                frame = renderer.render_frame(animation.state(time))
                frames.append(
                    Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("P", palette=Image.Palette.ADAPTIVE)
                )

            output = io.BytesIO()
            frames[0].save(
                output,
                format="GIF",
                save_all=True,
                append_images=frames[1:],
                duration=160,
                loop=0,
                optimize=True,
                disposal=2,
            )
            gif_bytes = output.getvalue()

        self.send_response(200)
        self.send_header("Content-Type", "image/gif")
        self.send_header("Content-Length", str(len(gif_bytes)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(gif_bytes)

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
