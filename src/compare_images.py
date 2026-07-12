import cv2
import os
import numpy as np
from skimage.metrics import structural_similarity as ssim



# ======================================
# Image Difference
# ======================================

def calculate_difference(img1, img2):

    difference = cv2.absdiff(
        img1,
        img2
    )

    return difference

cv2.imwrite(
    "outputs/input_compare.png",
    input_img
)

cv2.imwrite(
    "outputs/reference_compare.png",
    reference
)

# ======================================
# Similarity Calculation
# ======================================

def calculate_similarity(img1, img2):

    score = ssim(
        img1,
        img2
    )

    return score * 100



# ======================================
# Main Comparison
# ======================================

def compare_with_dataset(
        input_image,
        dataset_folder,
        output_folder
):


    os.makedirs(
        output_folder,
        exist_ok=True
    )


    input_img = cv2.imread(
        input_image,
        cv2.IMREAD_GRAYSCALE
    )


    if input_img is None:
        print("Input image not found")
        return



    scores = []



    # ----------------------------------
    # Search dataset images
    # ----------------------------------

    for file in os.listdir(dataset_folder):


        if file.endswith(
            "_processed.png"
        ):


            dataset_path = os.path.join(
                dataset_folder,
                file
            )


            reference = cv2.imread(
                dataset_path,
                cv2.IMREAD_GRAYSCALE
            )


            if reference is None:
                continue



            # Ensure same size

            reference = cv2.resize(
                reference,
                (
                    input_img.shape[1],
                    input_img.shape[0]
                )
            )



            # ----------------------------------
            # Image subtraction
            # ----------------------------------

            difference = calculate_difference(
                input_img,
                reference
            )


            # ----------------------------------
            # Similarity
            # ----------------------------------

            similarity = calculate_similarity(
                input_img,
                reference
            )


            scores.append(similarity)



            print("----------------------")
            print("Compared with:", file)
            print(
                "Similarity:",
                round(similarity,2),
                "%"
            )



            # Save difference image

            diff_path = os.path.join(
                output_folder,
                "difference_" + file
            )


            cv2.imwrite(
                diff_path,
                difference
            )



    # ----------------------------------
    # Final result
    # ----------------------------------

    if len(scores)>0:

        average = np.mean(scores)

        print("\n======================")
        print(
            "Sri Lankan Accent Similarity"
        )
        print(
            round(average,2),
            "%"
        )
        print("======================")

    else:

        print(
            "No dataset images found"
        )





# ======================================
# Test
# ======================================

if __name__=="__main__":


    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )


    input_image = os.path.join(
        project_folder,
        "test_input",
        "input_processed.png"
    )


    dataset_folder = os.path.join(
        project_folder,
        "dataset",
        "SriLankan"
    )


    output_folder = os.path.join(
        project_folder,
        "outputs"
    )


    compare_with_dataset(
        input_image,
        dataset_folder,
        output_folder
    )