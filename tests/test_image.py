import base64
import io
import random

import pytest
from PIL import Image

import sarashina_bot.image as image_module
from sarashina_bot.image import (
    MAX_ASPECT,
    MAX_INLINE_BYTES,
    MAX_PIXELS,
    MIN_PIXELS,
    ImageError,
    _fitted_size,
    prepare_image,
)

PNG_HEADER = "data:image/png;base64,"
JPEG_HEADER = "data:image/jpeg;base64,"


def encoded(image, format="PNG", **kwargs):
    buffer = io.BytesIO()
    image.save(buffer, format=format, **kwargs)
    return buffer.getvalue()


def solid(width, height, color=(255, 0, 0)):
    return Image.new("RGB", (width, height), color)


def noise(width, height):
    random.seed(0)
    image = Image.new("RGB", (width, height))
    image.putdata(
        [
            (random.randrange(256), random.randrange(256), random.randrange(256))
            for _ in range(width * height)
        ]
    )
    return image


def decode(data_url):
    header, payload = data_url.split(",", 1)
    assert header in (PNG_HEADER.rstrip(","), JPEG_HEADER.rstrip(","))
    data = base64.b64decode(payload)
    image = Image.open(io.BytesIO(data))
    assert image.format == ("PNG" if header == PNG_HEADER.rstrip(",") else "JPEG")
    return image, data


def assert_in_range(image):
    assert MIN_PIXELS <= image.width * image.height <= MAX_PIXELS


def test_large_image_is_downscaled_into_range():
    image, _ = decode(prepare_image(encoded(solid(3000, 1000))))

    assert_in_range(image)
    assert image.width > image.height
    assert image.format == "PNG"


def test_tiny_image_is_upscaled_into_range():
    image, _ = decode(prepare_image(encoded(solid(10, 10))))

    assert_in_range(image)
    assert image.width == image.height


def test_rounding_just_above_the_pixel_limit_is_fixed_up():
    # 1518 * 1518 = 2,304,324, so a rounded scale would still be over the limit.
    image, _ = decode(prepare_image(encoded(solid(1518, 1518))))

    assert_in_range(image)
    assert image.width * image.height <= MAX_PIXELS


def test_rounding_just_below_the_pixel_limit_is_fixed_up():
    # 100 * 500 = 50,000: one rounded step down would still be under the limit.
    image, _ = decode(prepare_image(encoded(solid(100, 500))))

    assert_in_range(image)


def test_aspect_ratio_over_200_is_rejected():
    with pytest.raises(ImageError) as excinfo:
        prepare_image(encoded(solid(1000, 4)))

    assert str(excinfo.value) == "縦横比が 200:1 を超える画像は読めません。"


def test_aspect_ratio_up_to_200_is_accepted():
    image, _ = decode(prepare_image(encoded(solid(1000, 5))))

    assert_in_range(image)
    assert image.width / image.height <= 200


SIZE_GRID = [
    (width, height)
    for width in (1, 5, 13, 100, 108, 200, 201, 1000, 3000, 21600, 40000)
    for height in (1, 5, 13, 100, 108, 200, 201, 1000, 3000, 21600, 40000)
    if max(width, height) <= min(width, height) * MAX_ASPECT
]


@pytest.mark.parametrize(("width", "height"), SIZE_GRID)
def test_fitted_size_keeps_pixels_and_aspect_in_range(width, height):
    fitted_width, fitted_height = _fitted_size(width, height)

    assert MIN_PIXELS <= fitted_width * fitted_height <= MAX_PIXELS
    assert max(fitted_width, fitted_height) <= min(fitted_width, fitted_height) * MAX_ASPECT


@pytest.mark.parametrize("format", ["WEBP", "GIF"])
def test_other_formats_are_reencoded_as_png(format):
    data_url = prepare_image(encoded(solid(60, 60), format=format))

    assert data_url.startswith(PNG_HEADER)
    assert_in_range(decode(data_url)[0])


def test_in_range_webp_is_reencoded_as_png():
    data_url = prepare_image(encoded(solid(300, 300), format="WEBP"))

    assert data_url.startswith(PNG_HEADER)
    image, _ = decode(data_url)
    assert image.format == "PNG"
    assert image.size == (300, 300)


def test_animated_gif_uses_the_first_frame():
    frames = [solid(60, 60, (255, 0, 0)), solid(60, 60, (0, 0, 255))]
    image, _ = decode(prepare_image(encoded(frames[0], format="GIF", save_all=True, append_images=frames[1:])))

    assert image.convert("RGB").getpixel((0, 0)) == (255, 0, 0)


def test_small_png_is_passed_through_unchanged():
    original = encoded(solid(300, 300))

    data_url = prepare_image(original)

    assert data_url.startswith(PNG_HEADER)
    assert base64.b64decode(data_url.split(",", 1)[1]) == original


def test_mpo_jpeg_is_passed_through_as_jpeg():
    first = solid(300, 300, (255, 0, 0))
    second = solid(300, 300, (0, 0, 255))
    original = encoded(first, format="MPO", save_all=True, append_images=[second])
    assert Image.open(io.BytesIO(original)).format == "MPO"

    data_url = prepare_image(original)

    assert data_url.startswith(JPEG_HEADER)
    assert base64.b64decode(data_url.split(",", 1)[1]) == original


def test_small_jpeg_is_passed_through_unchanged():
    original = encoded(solid(300, 300), format="JPEG")

    data_url = prepare_image(original)

    assert data_url.startswith(JPEG_HEADER)
    assert base64.b64decode(data_url.split(",", 1)[1]) == original


def test_exif_orientation_is_applied_and_reencoded():
    exif = Image.Exif()
    exif[0x0112] = 6
    original = encoded(solid(400, 300), format="JPEG", exif=exif)

    data_url = prepare_image(original)

    assert data_url.startswith(JPEG_HEADER)
    data = base64.b64decode(data_url.split(",", 1)[1])
    assert data != original
    image = Image.open(io.BytesIO(data))
    assert image.format == "JPEG"
    assert image.size == (300, 400)


@pytest.mark.parametrize("mode", ["I", "PA"])
def test_modes_png_cannot_store_are_converted(mode):
    if mode == "PA":
        image = solid(300, 300).convert("P").convert("PA")
    else:
        image = Image.new("I", (300, 300), 1000)

    data_url = prepare_image(encoded(image, format="TIFF"))

    assert data_url.startswith(PNG_HEADER)
    decoded, _ = decode(data_url)
    assert decoded.format == "PNG"


def test_resized_jpeg_is_reencoded_as_jpeg():
    data_url = prepare_image(encoded(solid(3000, 1000), format="JPEG"))

    assert data_url.startswith(JPEG_HEADER)
    assert_in_range(decode(data_url)[0])


def test_jpeg_fallback_puts_transparent_pixels_on_white(monkeypatch):
    random.seed(0)
    image = Image.new("RGBA", (300, 300))
    image.putdata(
        [
            (random.randrange(256), random.randrange(256), random.randrange(256), 0)
            for _ in range(300 * 300)
        ]
    )
    image.putpixel((0, 0), (0, 0, 0, 0))
    original = encoded(image, format="PNG")
    monkeypatch.setattr(image_module, "MAX_INLINE_BYTES", 100_000)

    data_url = prepare_image(original)

    assert data_url.startswith(JPEG_HEADER)
    decoded, _ = decode(data_url)
    assert all(channel >= 250 for channel in decoded.getpixel((0, 0)))


def test_noisy_png_over_the_inline_limit_falls_back_to_jpeg():
    original = encoded(noise(1300, 1300))
    assert len(original) > MAX_INLINE_BYTES

    data_url = prepare_image(original)

    assert data_url.startswith(JPEG_HEADER)
    image, data = decode(data_url)
    assert len(data) <= MAX_INLINE_BYTES
    assert_in_range(image)


def test_too_many_source_pixels_are_rejected_before_decoding(monkeypatch):
    original = encoded(solid(11, 10))
    monkeypatch.setattr(image_module, "MAX_SOURCE_PIXELS", 100)

    def fail_load(self):
        raise AssertionError("oversized image was decoded")

    monkeypatch.setattr(Image.Image, "load", fail_load)

    with pytest.raises(ImageError) as excinfo:
        prepare_image(original)

    assert str(excinfo.value) == "画像の画素数が多すぎて読めません（2,500 万画素まで）。"


def test_encoding_failures_become_image_errors(monkeypatch):
    def fail_save(image, format, *, quality=None):
        raise OSError("cannot encode")

    monkeypatch.setattr(image_module, "_save", fail_save)

    with pytest.raises(ImageError) as excinfo:
        prepare_image(encoded(solid(3000, 1000)))

    assert str(excinfo.value) == "この画像は読めませんでした。"


def test_corrupt_bytes_are_rejected():
    with pytest.raises(ImageError) as excinfo:
        prepare_image(b"not an image")

    assert str(excinfo.value) == "この画像は読めませんでした。"


def test_empty_bytes_are_rejected():
    with pytest.raises(ImageError):
        prepare_image(b"")
