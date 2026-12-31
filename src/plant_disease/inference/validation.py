from io import BytesIO

from PIL import Image, ImageOps


def validate_image(raw):
    if not raw or len(raw) > 10 * 1024**2:
        raise ValueError("Choose an image up to 10 MB.")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as img:
            if img.width * img.height > 25_000_000 or getattr(img, "n_frames", 1) != 1:
                raise ValueError("Choose one still image under 25 megapixels.")
            return ImageOps.exif_transpose(img).convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Choose a valid JPEG or PNG photograph.") from exc
