"""Image URL fetching and MNIST-compatible digit preprocessing."""

from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import requests
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
REQUEST_TIMEOUT = (5, 15)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class ImageFetchError(ValueError):
    """Raised when an image URL or payload cannot be fetched or decoded."""


@dataclass
class PreprocessedDigit:
    """Container holding the model tensor and base64 previews."""

    tensor: np.ndarray
    processed_data_url: str
    source_data_url: str
    resolved_url: str | None = None


def resolve_google_image_url(raw_url: str) -> str:
    """Extract the underlying image URL from Google Images wrapper links if present."""
    url = raw_url.strip()
    if not url:
        raise ImageFetchError("Please provide an image URL.")

    if url.startswith("data:"):
        return url

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ImageFetchError(
            "URL must start with http://, https://, or data:image/."
        )

    host = parsed.netloc.lower()
    if "google." in host and parsed.path in ("/imgres", "/url"):
        params = parse_qs(parsed.query)
        for key in ("imgurl", "url", "q"):
            candidate = params.get(key, [None])[0]
            if candidate:
                candidate = unquote(candidate).strip()
                cand_parsed = urlparse(candidate)
                if cand_parsed.scheme in ("http", "https") and cand_parsed.netloc:
                    return candidate

    return url


def _decode_data_url(data_url: str) -> bytes:
    """Decode a base64 data:image/... URL into raw image bytes."""
    header, sep, payload = data_url.partition(",")
    if not sep or ";base64" not in header.lower():
        raise ImageFetchError("Only base64-encoded data:image/... URLs are supported.")
    if not header.lower().startswith("data:image/"):
        raise ImageFetchError("Data URL must have an image/* MIME type.")
    try:
        raw = base64.b64decode(payload, validate=True)
    except binascii.Error as exc:
        raise ImageFetchError(f"Invalid base64 image data: {exc}") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise ImageFetchError("Image exceeds the 10 MB size limit.")
    return raw


def fetch_image_bytes(raw_url: str) -> tuple[bytes, str]:
    """Fetch raw image bytes from a direct URL, Google Images URL, or data URL."""
    resolved = resolve_google_image_url(raw_url)
    if resolved.startswith("data:"):
        return _decode_data_url(resolved), "data:image"

    session = requests.Session()
    try:
        resp = session.get(
            resolved,
            headers=BROWSER_HEADERS,
            timeout=REQUEST_TIMEOUT,
            stream=True,
            allow_redirects=True,
        )
        if resp.status_code == 403:
            parsed = urlparse(resolved)
            retry_headers = {
                **BROWSER_HEADERS,
                "Referer": f"{parsed.scheme}://{parsed.netloc}/",
            }
            resp.close()
            resp = session.get(
                resolved,
                headers=retry_headers,
                timeout=REQUEST_TIMEOUT,
                stream=True,
                allow_redirects=True,
            )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise ImageFetchError(f"Could not download image from URL: {exc}") from exc

    content_type = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in content_type or "application/xhtml" in content_type:
        resp.close()
        raise ImageFetchError(
            "That URL points to a webpage rather than an image file. "
            "On Google Images, right-click the image and select 'Copy image address'."
        )

    chunks: list[bytes] = []
    total = 0
    try:
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > MAX_IMAGE_BYTES:
                raise ImageFetchError("Remote image exceeds the 10 MB size limit.")
            chunks.append(chunk)
    finally:
        resp.close()

    data = b"".join(chunks)
    if not data:
        raise ImageFetchError("Downloaded image response was empty.")
    return data, resp.url or resolved


def _composite_alpha(img: Image.Image) -> Image.Image:
    """Flatten transparent images onto a contrasting solid background."""
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if not has_alpha:
        return img

    rgba = img.convert("RGBA")
    arr = np.asarray(rgba)
    alpha = arr[..., 3]
    opaque_mask = alpha > 128

    bg_color = (255, 255, 255, 255)
    if np.any(opaque_mask):
        rgb_opaque = arr[..., :3][opaque_mask]
        luminance = (
            0.299 * rgb_opaque[:, 0]
            + 0.587 * rgb_opaque[:, 1]
            + 0.114 * rgb_opaque[:, 2]
        )
        if float(np.mean(luminance)) >= 128.0:
            bg_color = (0, 0, 0, 255)

    canvas = Image.new("RGBA", rgba.size, bg_color)
    composited = Image.alpha_composite(canvas, rgba)
    return composited.convert("RGB")


def _otsu_threshold(values: np.ndarray) -> float:
    """Compute Otsu's threshold for a 2D array in [0, 255]."""
    hist, _ = np.histogram(values.ravel(), bins=256, range=(0, 256))
    total = values.size
    if total == 0:
        return 128.0

    sum_total = float(np.dot(np.arange(256, dtype=np.float64), hist))
    sum_bg = 0.0
    weight_bg = 0
    best_var = -1.0
    best_thresh = 128.0

    for t in range(256):
        weight_bg += int(hist[t])
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += float(t * hist[t])
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_thresh = float(t)
    return best_thresh


def _encode_png_data_url(img: Image.Image) -> str:
    """Encode a PIL image as a PNG data URL."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def preprocess_image_bytes(
    raw_bytes: bytes, resolved_url: str | None = None
) -> PreprocessedDigit:
    """Convert raw image bytes into a normalized (1, 28, 28, 1) MNIST tensor."""
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img)
        pil_img.load()
    except Exception as exc:
        raise ImageFetchError(
            "The downloaded content could not be decoded as a valid image."
        ) from exc

    source_preview = pil_img.convert("RGBA")
    source_preview.thumbnail((320, 320), Image.Resampling.LANCZOS)
    source_data_url = _encode_png_data_url(source_preview)

    flat_img = _composite_alpha(pil_img).convert("L")
    gray = np.asarray(flat_img, dtype=np.float32)

    # Detect polarity from the outer border pixels (light background -> invert).
    border = np.concatenate(
        [
            gray[:2, :].ravel(),
            gray[-2:, :].ravel(),
            gray[:, :2].ravel(),
            gray[:, -2:].ravel(),
        ]
    )
    if float(np.median(border)) > 127.0:
        gray = 255.0 - gray

    # Suppress uniform background offset.
    bg_level = float(np.percentile(gray, 15))
    work = np.clip(gray - bg_level, 0.0, 255.0)
    peak = float(np.max(work))
    if peak < 15.0:
        raise ImageFetchError("No visible digit was detected in the image.")
    work = (work / peak) * 255.0

    thresh = max(_otsu_threshold(work) * 0.45, 25.0)
    mask = work > thresh
    if not np.any(mask):
        raise ImageFetchError("No visible digit foreground could be segmented.")

    cleaned = np.where(mask, work, 0.0)
    ys, xs = np.nonzero(cleaned > 20.0)
    if ys.size == 0 or xs.size == 0:
        raise ImageFetchError("No digit bounding box found in the image.")

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    cropped = cleaned[y_min : y_max + 1, x_min : x_max + 1]

    # Gently thicken ultra-thin strokes on large images before shrinking to 20x20.
    h, w = cropped.shape
    fg_density = float(np.mean(cropped > 20.0))
    crop_pil = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8), mode="L")
    if max(h, w) >= 80 and fg_density < 0.16:
        crop_pil = crop_pil.filter(ImageFilter.MaxFilter(size=3))

    # Fit inside a 20x20 box while preserving aspect ratio (MNIST standard).
    scale = 20.0 / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = crop_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized_arr = np.asarray(resized, dtype=np.float32)

    canvas = np.zeros((28, 28), dtype=np.float32)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized_arr

    # Center by center of mass at (14, 14) on the 28x28 grid.
    total_mass = float(np.sum(canvas))
    if total_mass > 0.0:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = 13.5 - float(cy)
        shift_x = 13.5 - float(cx)
        canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), order=1, mode="constant")

    canvas = np.clip(canvas, 0.0, 255.0)
    max_val = float(np.max(canvas))
    if max_val > 0.0 and max_val < 200.0:
        canvas = (canvas / max_val) * 255.0

    preview_28 = Image.fromarray(canvas.astype(np.uint8), mode="L").resize(
        (140, 140), Image.Resampling.NEAREST
    )
    processed_data_url = _encode_png_data_url(preview_28)

    tensor = (canvas / 255.0).astype(np.float32)[np.newaxis, ..., np.newaxis]
    return PreprocessedDigit(
        tensor=tensor,
        processed_data_url=processed_data_url,
        source_data_url=source_data_url,
        resolved_url=resolved_url,
    )


def preprocess_from_url(raw_url: str) -> PreprocessedDigit:
    """Download an image URL (or decode a data URL) and preprocess it for MNIST."""
    raw_bytes, resolved = fetch_image_bytes(raw_url)
    return preprocess_image_bytes(raw_bytes, resolved_url=resolved)


def preprocess_from_base64(image_data: str) -> PreprocessedDigit:
    """Decode a base64 string or data URL from upload/canvas and preprocess it."""
    payload = image_data.strip()
    if payload.startswith("data:"):
        raw_bytes = _decode_data_url(payload)
    else:
        try:
            raw_bytes = base64.b64decode(payload, validate=True)
        except binascii.Error as exc:
            raise ImageFetchError(f"Invalid base64 image payload: {exc}") from exc
    return preprocess_image_bytes(raw_bytes, resolved_url=None)

