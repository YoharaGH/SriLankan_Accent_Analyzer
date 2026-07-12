import cv2
import os
import numpy as np



# ======================================
# Parameters
# ======================================

IMAGE_SIZE = (512,512)



# ======================================
# Preprocessing Function
# ======================================

def preprocess_image(input_path, output_path):


    # ------------------------------
    # Read image
    # ------------------------------

    img = cv2.imread(
        input_path
    )


    if img is None:
        print("Cannot load image")
        return



    # ------------------------------
    # Convert to grayscale
    # ------------------------------

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )



    # ------------------------------
    # Resize
    # ------------------------------

    resized = cv2.resize(
        gray,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA
    )



    # ------------------------------
    # Normalize intensity
    # ------------------------------

    normalized = cv2.normalize(
        resized,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )



    # ------------------------------
    # Histogram Equalization
    # ------------------------------

    equalized = cv2.equalizeHist(
        normalized
    )



    # ------------------------------
    # Gaussian filtering
    # ------------------------------

    filtered = cv2.GaussianBlur(
        equalized,
        (3,3),
        0
    )



    # ------------------------------
    # Edge enhancement
    # ------------------------------

    edges = cv2.Canny(
        filtered,
        50,
        150
    )



    # ------------------------------
    # Combine intensity + edges
    # ------------------------------

    processed = cv2.addWeighted(
        filtered,
        0.7,
        edges,
        0.3,
        0
    )



    # Save

    cv2.imwrite(
        output_path,
        processed
    )


    print("Processed image saved:")
    print(output_path)





# ======================================
# Test
# ======================================

if __name__ == "__main__":


    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )


    input_image = os.path.join(
        project_folder,
        "test_input",
        "input.png"
    )


    output_folder = os.path.join(
        project_folder,
        "test_input"
    )


    output_image = os.path.join(
        output_folder,
        "input_processed.png"
    )


    preprocess_image(
        input_image,
        output_image
    )