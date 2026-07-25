import cv2
import os
import numpy as np
from preprocess import process_intensity, add_edges


def build_reference(dataset_folder, reference_path):

    intensity_images = []

    for file in os.listdir(dataset_folder):

        # Use RAW spectrogram pngs, not the already-edged _processed ones
        if file.endswith(".png") and "processed" not in file:

            path = os.path.join(dataset_folder, file)

            filtered = process_intensity(path)

            if filtered is not None:
                intensity_images.append(filtered)

    if len(intensity_images) == 0:
        print("No raw dataset images found to build reference")
        return None

    stacked = np.stack(intensity_images, axis=0).astype(np.float32)

    averaged_intensity = np.mean(stacked, axis=0).astype(np.uint8)

    # Apply edge detection ONCE, on the averaged (cleaner) intensity image
    reference = add_edges(averaged_intensity)

    cv2.imwrite(reference_path, reference)

    print("Reference image built from", len(intensity_images), "samples")
    print("Saved:", reference_path)

    return reference_path


if __name__ == "__main__":

    project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_folder = os.path.join(project_folder, "dataset", "SriLankan")
    reference_path = os.path.join(dataset_folder, "reference_processed.png")

    build_reference(dataset_folder, reference_path)