import os
from preprocess import preprocess_image


# ======================================
# Process all raw spectrograms in dataset
# ======================================

def process_all(dataset_folder):

    print("Processing dataset images...")

    for file in os.listdir(dataset_folder):

        if file.endswith(".png") and "processed" not in file:

            input_path = os.path.join(dataset_folder, file)

            output_path = os.path.join(
                dataset_folder,
                file.replace(".png", "_processed.png")
            )

            preprocess_image(input_path, output_path)

    print("Dataset preprocessing completed")


# ======================================
# Test
# ======================================

if __name__ == "__main__":

    project_folder = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    dataset_folder = os.path.join(project_folder, "dataset", "SriLankan")

    process_all(dataset_folder)