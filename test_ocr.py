from PIL import Image
from src.image_ocr import extract_text

image = Image.open("sample_post.png")

text = extract_text(image)

print("Extracted Text:")
print(text)