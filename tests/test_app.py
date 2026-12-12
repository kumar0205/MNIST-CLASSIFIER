"""Automated tests for Google Images URL handling, preprocessing, and FastAPI endpoints."""

from __future__ import annotations

import base64
import io
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app import app
from preprocess import ImageFetchError, preprocess_from_url, resolve_google_image_url


def _render_digit_bytes(
    digit_fn,
    *,
    size: tuple[int, int] = (200, 200),
    bg: str | tuple[int, int, int, int] = "white",
    fg: str | tuple[int, int, int, int] = "black",
    fmt: str = "PNG",
) -> bytes:
    mode = "RGBA" if isinstance(bg, tuple) and len(bg) == 4 else "RGB"
    img = Image.new(mode, size, bg)
    draw = ImageDraw.Draw(img)
    digit_fn(draw, size, fg)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _draw_zero(draw: ImageDraw.ImageDraw, size: tuple[int, int], fg) -> None:
    w, h = size
    draw.ellipse((w * 0.28, h * 0.16, w * 0.72, h * 0.84), outline=fg, width=max(8, w // 12))


def _draw_one(draw: ImageDraw.ImageDraw, size: tuple[int, int], fg) -> None:
    w, h = size
    draw.line([(w * 0.5, h * 0.15), (w * 0.5, h * 0.85)], fill=fg, width=max(8, w // 12))


def _draw_seven(draw: ImageDraw.ImageDraw, size: tuple[int, int], fg) -> None:
    w, h = size
    lw = max(8, w // 12)
    draw.line([(w * 0.25, h * 0.2), (w * 0.75, h * 0.2), (w * 0.42, h * 0.85)], fill=fg, width=lw)


class MnistWebAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.routes = {
            "/digit0-white-bg.png": (
                "image/png",
                _render_digit_bytes(_draw_zero, bg="white", fg="black", fmt="PNG"),
            ),
            "/digit7-jpg.jpg": (
                "image/jpeg",
                _render_digit_bytes(_draw_seven, size=(240, 180), bg="white", fg="black", fmt="JPEG"),
            ),
            "/digit1-transparent.png": (
                "image/png",
                _render_digit_bytes(
                    _draw_one,
                    bg=(255, 255, 255, 0),
                    fg=(10, 10, 10, 255),
                    fmt="PNG",
                ),
            ),
            "/not-an-image": ("text/html; charset=utf-8", b"<html><body>Hello</body></html>"),
        }

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path not in cls.routes:
                    self.send_response(404)
                    self.end_headers()
                    return
                ctype, payload = cls.routes[self.path]
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):  # noqa: A002
                return

        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_cm.__exit__(None, None, None)
        cls.server.shutdown()
        cls.server.server_close()

    def test_index_serves_html(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers.get("content-type", ""))
        self.assertIn("MNIST Digit Classifier", resp.text)

    def test_google_imgres_url_extraction(self) -> None:
        wrapped = (
            "https://www.google.com/imgres?imgurl="
            "https%3A%2F%2Fexample.com%2Fimages%2Fdigit7.png"
            "&imgrefurl=https%3A%2F%2Fexample.com&tbnid=abc123"
        )
        self.assertEqual(
            resolve_google_image_url(wrapped),
            "https://example.com/images/digit7.png",
        )
        wrapped_images_sub = (
            "https://images.google.com/imgres?imgurl="
            "https%3A%2F%2Fencrypted-tbn0.gstatic.com%2Fimages%3Fq%3Dtbn%3AANd9GcTest"
        )
        self.assertEqual(
            resolve_google_image_url(wrapped_images_sub),
            "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTest",
        )

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["model_loaded"])
        self.assertEqual(body["metadata"]["model_file"], "mnist_trained_model.keras")

    def test_predict_url_white_bg_png(self) -> None:
        url = f"http://127.0.0.1:{self.port}/digit0-white-bg.png"
        resp = self.client.post("/api/predict/url", json={"url": url})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["digit"], 0)
        self.assertGreater(body["confidence"], 0.8)
        self.assertEqual(len(body["probabilities"]), 10)
        self.assertTrue(body["processed_preview"].startswith("data:image/png;base64,"))

    def test_predict_url_jpeg_non_square(self) -> None:
        url = f"http://127.0.0.1:{self.port}/digit7-jpg.jpg"
        resp = self.client.post("/api/predict/url", json={"url": url})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["digit"], 7)

    def test_predict_url_transparent_png(self) -> None:
        url = f"http://127.0.0.1:{self.port}/digit1-transparent.png"
        resp = self.client.post("/api/predict/url", json={"url": url})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["digit"], 1)

    def test_predict_google_wrapped_local_url(self) -> None:
        target = f"http://127.0.0.1:{self.port}/digit0-white-bg.png"
        wrapped = f"https://www.google.com/imgres?imgurl={target}&imgrefurl=https://example.com"
        resp = self.client.post("/api/predict/url", json={"url": wrapped})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["digit"], 0)
        self.assertEqual(resp.json()["resolved_url"], target)

    def test_predict_data_url(self) -> None:
        raw = _render_digit_bytes(_draw_seven, bg="white", fg="black", fmt="PNG")
        data_url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        resp = self.client.post("/api/predict/url", json={"url": data_url})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["digit"], 7)

    def test_predict_base64_endpoint(self) -> None:
        raw = _render_digit_bytes(_draw_zero, bg="black", fg="white", fmt="PNG")
        data_url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        resp = self.client.post("/api/predict/base64", json={"image": data_url})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["digit"], 0)

    def test_html_url_rejected_cleanly(self) -> None:
        url = f"http://127.0.0.1:{self.port}/not-an-image"
        resp = self.client.post("/api/predict/url", json={"url": url})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("webpage", resp.json()["detail"].lower())

    def test_invalid_scheme_rejected(self) -> None:
        with self.assertRaises(ImageFetchError):
            preprocess_from_url("ftp://example.com/digit.png")


if __name__ == "__main__":
    unittest.main()

