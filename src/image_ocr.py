import easyocr
import numpy as np
from PIL import Image
from functools import lru_cache


@lru_cache(maxsize=1)
def load_reader():
    return easyocr.Reader(["en"], gpu=False)


def extract_text(image):
    reader = load_reader()

    image = image.convert("RGB")
    image_array = np.array(image)

    results = reader.readtext(image_array, detail=0)

    return " ".join(results).strip()