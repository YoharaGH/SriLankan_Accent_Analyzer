import cv2
import numpy as np
import os


def shift_image(image, dx, dy):

    rows, cols = image.shape


    matrix = np.float32([
        [1, 0, dx],
        [0, 1, dy]
    ])


    shifted = cv2.warpAffine(
        image,
        matrix,
        (cols, rows)
    )


    return shifted





# =====================================
# Alignment Function
# =====================================

def align_images(reference_path, input_path, output_path):


    # Read images

    reference = cv2.imread(
        reference_path,
        cv2.IMREAD_GRAYSCALE
    )


    input_img = cv2.imread(
        input_path,
        cv2.IMREAD_GRAYSCALE
    )



    if reference is None or input_img is None:
        print("Image loading error")
        return



    # Make same size

    input_img = cv2.resize(
        input_img,
        (
            reference.shape[1],
            reference.shape[0]
        )
    )



    # Convert to float32
    # Required by phaseCorrelate

    ref_float = np.float32(reference)
    input_float = np.float32(input_img)



    # =====================================
    # Phase correlation
    # =====================================

    shift, response = cv2.phaseCorrelate(
        ref_float,
        input_float
    )


    dx = shift[0]
    dy = shift[1]



    print("--------------------------------")
    print("Estimated shift")
    print("X shift :", dx)
    print("Y shift :", dy)
    print("Correlation response :", response)
    print("--------------------------------")



    # =====================================
    # Shift image
    # =====================================

    aligned = shift_image(
        input_img,
        dx,
        dy
    )



    # Save result

    cv2.imwrite(
        output_path,
        aligned
    )


    print("Aligned image saved:")
    print(output_path)





# =====================================
# Test
# =====================================

if __name__ == "__main__":


    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )


    reference = os.path.join(
        project_folder,
        "outputs",
        "reference_processed.png"
    )


    input_image = os.path.join(
        project_folder,
        "outputs",
        "input_processed.png"
    )


    output = os.path.join(
        project_folder,
        "outputs",
        "aligned.png"
    )



    align_images(
        reference,
        input_image,
        output
    )