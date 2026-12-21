from io import BytesIO

import cv2
import numpy as np
from PIL import Image as PILImage

from .preprocessing import preprocess
from .segmentation import connected_components, watershed


def decode_upload(data):
    if not data or len(data) > 10 * 1024 * 1024:
        raise ValueError("Boş olmayan, en fazla 10 MB boyutunda bir görüntü seçin.")
    try:
        with PILImage.open(BytesIO(data), formats=("PNG", "JPEG", "TIFF")) as header:
            width, height = header.size
            animated = getattr(header, "is_animated", False)
    except (OSError, SyntaxError, ValueError, PILImage.DecompressionBombError) as exc:
        raise ValueError("Dosya okunamadı. Geçerli bir PNG, JPEG veya TIFF seçin.") from exc
    if animated:
        raise ValueError("Tek kareli bir görüntü seçin.")
    if width * height > 4_000_000 or max(width, height) > 8192:
        raise ValueError("En fazla 4 milyon piksel ve kenar başına 8192 piksel desteklenir.")
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError("Görüntü çözülemedi. Dosyayı PNG olarak kaydedip tekrar deneyin.") from exc
    if image is None or image.shape[:2] != (height, width):
        raise ValueError("Görüntü okunamadı. Dosyanın eksiksiz olduğunu kontrol edin.")
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError("8 veya 16 bit işaretsiz görüntü seçin.")
    return image


def compare_image(image):
    stages = preprocess(image)
    if image.ndim == 2:
        original = cv2.cvtColor(stages.gray, cv2.COLOR_GRAY2BGR)
    else:
        original = image[:, :, :3]
        if image.dtype == np.uint16:
            original = (original >> 8).astype(np.uint8)
    return original, stages, connected_components(stages.mask), watershed(stages.mask)
