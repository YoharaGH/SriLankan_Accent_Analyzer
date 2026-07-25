import cv2
import os
import numpy as np
from skimage.metrics import structural_similarity as ssim


# ======================================
# Similarity Calculation
# ======================================

def calculate_similarity(img1, img2):

    score = ssim(img1, img2)

    return score * 100


# ======================================
# Image Difference
# ======================================

def calculate_difference(img1, img2):

    difference = cv2.absdiff(img1, img2)

    return difference


# ======================================
# Compare input against the single reference
# ======================================

def compare_with_reference(input_image_path, reference_path, output_folder):

    os.makedirs(output_folder, exist_ok=True)

    input_img = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)
    reference = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)

    if input_img is None or reference is None:
        print("Error loading input or reference image")
        return None

    reference = cv2.resize(
        reference,
        (input_img.shape[1], input_img.shape[0])
    )

    similarity = calculate_similarity(input_img, reference)
    difference = calculate_difference(input_img, reference)

    diff_path = os.path.join(output_folder, "difference_reference.png")
    cv2.imwrite(diff_path, difference)

    reference_name = os.path.basename(reference_path)

    print("\n+----------------------------+----------------+")
    print("| {:<27}| {:<15}|".format("Reference Image", "Similarity"))
    print("+----------------------------+----------------+")
    print("| {:<27}| {:<15}|".format(reference_name, str(round(similarity, 2)) + " %"))
    print("+----------------------------+----------------+\n")

    return similarity


if __name__ == "__main__":

    project_folder = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    input_image = os.path.join(project_folder, "test_input", "input_processed.png")
    reference_path = os.path.join(project_folder, "dataset", "SriLankan", "reference_processed.png")
    output_folder = os.path.join(project_folder, "outputs")

    compare_with_reference(input_image, reference_path, output_folder)