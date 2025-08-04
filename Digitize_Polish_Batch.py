# This script digitizes images by cleaning them and converting them to vector format.
# It uses OpenCV for image processing and svgwrite for SVG generation.
# The user can choose between contour and centerline vectorization methods.
# The script also includes a GUI file picker for selecting images.
# It requires the following libraries: OpenCV, NumPy, svgwrite, scikit-image, and tkinter.
#The script is designed to run on macOS, but can be adapted for other operating systems.
import os
import cv2
import numpy as np
from tkinter import Tk, filedialog
from PIL import Image, ImageEnhance

def select_images():
    root = Tk()
    root.withdraw()
    file_paths = filedialog.askopenfilenames(
        title="Select images to process",
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff")]
    )
    return list(file_paths)

def vectorize_image(image_path, threshold=127, saturation_reduction=1.0, mode="contour"):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Reduce saturation if necessary
    if saturation_reduction < 1.0:
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        converter = ImageEnhance.Color(pil_image)
        pil_image = converter.enhance(saturation_reduction)
        image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    if mode == "contour":
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result = np.ones_like(image) * 255  # White background
        cv2.drawContours(result, contours, -1, (0, 0, 0), 1)  # Draw in black
    elif mode == "centerline":
        result = cv2.ximgproc.thinning(thresh)
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError("Invalid mode selected. Choose 'contour' or 'centerline'.")

    return result

def main():
    image_paths = select_images()
    if not image_paths:
        print("No images selected.")
        return

    output_folder = os.path.join(os.path.dirname(image_paths[0]), "output")
    os.makedirs(output_folder, exist_ok=True)

    print("\n--- Batch Vectorization ---")
    try:
        threshold = int(input("Enter threshold value (0-255, default 127): ") or 127)
        saturation = float(input("Enter saturation reduction (0.0 to 1.0, default 1.0): ") or 1.0)
        mode = input("Choose mode: 'contour' or 'centerline' (default: contour): ") or "contour"
    except ValueError:
        print("Invalid input. Using default settings.")
        threshold = 127
        saturation = 1.0
        mode = "contour"

    for i, image_path in enumerate(image_paths, 1):
        try:
            print(f"Processing {i}/{len(image_paths)}: {os.path.basename(image_path)}")
            result = vectorize_image(image_path, threshold, saturation, mode)
            filename = os.path.basename(image_path)
            save_path = os.path.join(output_folder, filename)
            cv2.imwrite(save_path, result)
        except Exception as e:
            print(f"Failed to process {image_path}: {e}")

    print(f"\nAll done! Vectorized images saved to: {output_folder}")
    try:
        import subprocess
        subprocess.run(["open", output_folder])
    except Exception:
        pass

if __name__ == "__main__":
    main()
