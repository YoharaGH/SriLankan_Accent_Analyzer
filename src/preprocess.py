import cv2
import os
import numpy as np


IMAGE_SIZE = (512, 512)


# ======================================
# Stage 1: Intensity processing (no edges yet)
# ======================================

def process_intensity(input_path):

    img = cv2.imread(input_path)

    if img is None:
        print("Cannot load image:", input_path)
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    normalized = cv2.normalize(resized, None, 0, 255, cv2.NORM_MINMAX)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(normalized)

    filtered = cv2.GaussianBlur(equalized, (3, 3), 0)

    return filtered


# ======================================
# Stage 2: Add edges to an intensity image
# ======================================

def add_edges(filtered):

    high_thresh, _ = cv2.threshold(
        filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    low_thresh = 0.5 * high_thresh

    edges = cv2.Canny(filtered, low_thresh, high_thresh)

    processed = cv2.addWeighted(filtered, 0.7, edges, 0.3, 0)

    return processed


# ======================================
# Full pipeline (used for individual samples/test input)
# ======================================

def preprocess_image(input_path, output_path):

    filtered = process_intensity(input_path)

    if filtered is None:
        return

    processed = add_edges(filtered)

    cv2.imwrite(output_path, processed)

    print("Processed image saved:")
    print(output_path)


if __name__ == "__main__":

    project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_image = os.path.join(project_folder, "test_input", "input.png")
    output_image = os.path.join(project_folder, "test_input", "input_processed.png")

    preprocess_image(input_image, output_image)