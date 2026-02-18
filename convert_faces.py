from PIL import Image
import os

input_folder = "data/faces"
output_folder = "data/faces_clean"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    path = os.path.join(input_folder, file)

    try:
        img = Image.open(path)

        # force true 8-bit RGB
        img = img.convert("RGB")

        new_path = os.path.join(output_folder, os.path.splitext(file)[0] + ".jpg")
        img.save(new_path, "JPEG", quality=95, subsampling=0)

        print("Converted:", file)

    except Exception as e:
        print("Failed:", file, e)
