from __future__ import annotations

import base64
import io
import math

from PIL import Image, ImageOps

# The API rejects images outside these pixel bounds and this aspect ratio.
MIN_PIXELS = 50_176
MAX_PIXELS = 2_304_000
MAX_ASPECT = 200
# Decoding is what costs memory; refuse large headers before load() runs.
MAX_SOURCE_PIXELS = 25_000_000
# The whole request body is capped at ~8 MiB, so the encoded image stays well below it.
MAX_INLINE_BYTES = 4 * 1024 * 1024

_UNREADABLE = "この画像は読めませんでした。"
_ASPECT_REJECTED = "縦横比が 200:1 を超える画像は読めません。"
_SOURCE_TOO_MANY_PIXELS = "画像の画素数が多すぎて読めません（2,500 万画素まで）。"

# Any other value means exif_transpose changes the pixels, so the original bytes are stale.
_ORIENTATION = 0x0112
# PNG cannot store some modes Pillow opens (CMYK, F, I, PA); the rest pass through untouched.
_PNG_MODES = frozenset({"1", "L", "LA", "P", "RGB", "RGBA", "I;16"})


class ImageError(Exception):
    """Carries a Japanese message the bot can send to the user as is."""


def prepare_image(data: bytes) -> str:
    """Return a data URL for one image the API accepts, or raise ImageError.

    Pure CPU work: the caller runs this off the event loop.
    """
    image, source_format = _load(data)
    transposed = _apply_orientation(image)
    width, height = image.size
    if max(width, height) > min(width, height) * MAX_ASPECT:
        raise ImageError(_ASPECT_REJECTED)
    size = _fitted_size(width, height)
    if (
        size == (width, height)
        and not transposed
        and source_format in ("PNG", "JPEG")
        and len(data) <= MAX_INLINE_BYTES
    ):
        # Re-encoding an already acceptable image would only lose quality.
        return _data_url(data, source_format)
    if size != (width, height):
        image = image.resize(size, Image.Resampling.LANCZOS)
    try:
        encoded, output_format = _encode(image, source_format)
    except (OSError, ValueError) as exc:
        raise ImageError(_UNREADABLE) from exc
    return _data_url(encoded, output_format)


def _load(data: bytes) -> tuple[Image.Image, str | None]:
    try:
        image = Image.open(io.BytesIO(data))
        # Image.open only reads the header, so image.size is available before decoding.
        # Pillow's bomb check only fires around 179M pixels, far above our limit, so
        # reject by header here: decoding a compressed 25M+ pixel image can OOM the pod.
        width, height = image.size
        if width * height > MAX_SOURCE_PIXELS:
            raise ImageError(_SOURCE_TOO_MANY_PIXELS)
        image.seek(0)
        image.load()
        # Many phone/camera JPEGs are reported as MPO; the bytes are still JPEG.
        source_format = "JPEG" if image.format == "MPO" else image.format
        return image, source_format
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageError(_UNREADABLE) from exc


def _apply_orientation(image: Image.Image) -> bool:
    orientation = image.getexif().get(_ORIENTATION, 1)
    # In place keeps the decoded frame; the API should see the image upright.
    ImageOps.exif_transpose(image, in_place=True)
    return orientation != 1


def _fitted_size(width: int, height: int) -> tuple[int, int]:
    pixels = width * height
    if MIN_PIXELS <= pixels <= MAX_PIXELS:
        return width, height
    landscape = width >= height
    short = min(width, height)
    long = max(width, height)
    target = MIN_PIXELS if pixels < MIN_PIXELS else MAX_PIXELS

    def fitted(short_side: int) -> tuple[int, int]:
        # Round the long side from the original ratio. For a ratio <= 200 this stays
        # <= short_side * 200, which rounding each side independently does not.
        long_side = max(1, round(short_side * long / short))
        return (long_side, short_side) if landscape else (short_side, long_side)

    # The pixel count grows with the short side, so start near the target and walk.
    new_short = max(1, round(math.sqrt(target * short / long)))
    if pixels < MIN_PIXELS:
        while _pixels(fitted(new_short)) < MIN_PIXELS:
            new_short += 1
    else:
        while _pixels(fitted(new_short)) > MAX_PIXELS:
            new_short -= 1
    # Re-check both bounds after the aspect-driven rounding.
    while _pixels(fitted(new_short)) > MAX_PIXELS:
        new_short -= 1
    while _pixels(fitted(new_short)) < MIN_PIXELS:
        new_short += 1
    return fitted(new_short)


def _pixels(size: tuple[int, int]) -> int:
    return size[0] * size[1]


def _encode(image: Image.Image, source_format: str | None) -> tuple[bytes, str]:
    if source_format == "JPEG":
        encoded = _save(_on_white(image), "JPEG", quality=90)
        if len(encoded) <= MAX_INLINE_BYTES:
            return encoded, "JPEG"
    else:
        encoded = _save(_for_png(image), "PNG")
        if len(encoded) <= MAX_INLINE_BYTES:
            return encoded, "PNG"
    # Last resort: JPEG is far smaller for photos, but it is lossy, so keep it second.
    encoded = _save(_on_white(image), "JPEG", quality=85)
    if len(encoded) > MAX_INLINE_BYTES:
        raise ImageError(_UNREADABLE)
    return encoded, "JPEG"


def _for_png(image: Image.Image) -> Image.Image:
    if image.mode in _PNG_MODES:
        return image
    return image.convert("RGBA" if "A" in image.getbands() else "RGB")


def _on_white(image: Image.Image) -> Image.Image:
    """JPEG has no alpha, so transparent pixels go onto white instead of turning black."""
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _save(image: Image.Image, format: str, *, quality: int | None = None) -> bytes:
    buffer = io.BytesIO()
    options = {} if quality is None else {"quality": quality}
    image.save(buffer, format=format, **options)
    return buffer.getvalue()


def _data_url(data: bytes, format: str) -> str:
    media = "image/png" if format == "PNG" else "image/jpeg"
    return f"data:{media};base64,{base64.b64encode(data).decode('ascii')}"
