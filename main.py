import os
import sys

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
)

from record_input import record_audio
from generate_spectrogram import create_spectrogram
from preprocess import preprocess_image
from process_dataset import process_all
from build_reference import build_reference
from compare_images import compare_with_reference


project_folder = os.path.dirname(os.path.abspath(__file__))

test_input_folder = os.path.join(project_folder, "test_input")
dataset_folder = os.path.join(project_folder, "dataset", "SriLankan")
output_folder = os.path.join(project_folder, "outputs")

reference_path = os.path.join(dataset_folder, "reference_processed.png")

os.makedirs(test_input_folder, exist_ok=True)
os.makedirs(dataset_folder, exist_ok=True)
os.makedirs(output_folder, exist_ok=True)


def add_dataset_sample():

    speaker = input("Enter speaker name: ")
    sample_number = input("Enter sample number: ")

    file_name = speaker + "_" + sample_number

    wav_path = os.path.join(dataset_folder, file_name + ".wav")
    png_path = os.path.join(dataset_folder, file_name + ".png")
    processed_path = os.path.join(dataset_folder, file_name + "_processed.png")

    record_audio(wav_path)
    create_spectrogram(wav_path, png_path)
    preprocess_image(png_path, processed_path)

    print("\nDataset sample added:", file_name)


def test_input():

    if not os.path.exists(reference_path):
        print("\nNo reference image found. Run option 3 first to build one.")
        return

    wav_path = os.path.join(test_input_folder, "input.wav")
    png_path = os.path.join(test_input_folder, "input.png")
    processed_path = os.path.join(test_input_folder, "input_processed.png")

    record_audio(wav_path)
    create_spectrogram(wav_path, png_path)
    preprocess_image(png_path, processed_path)

    print("\nComparing against reference...\n")

    compare_with_reference(processed_path, reference_path, output_folder)


def reprocess_dataset():

    process_all(dataset_folder)
    build_reference(dataset_folder, reference_path)
    print("\nDataset reprocessed and reference image rebuilt.")


def main():

    while True:

        print("\n================================")
        print("Sri Lankan Accent Analyzer")
        print("================================")
        print("1. Add a new dataset sample")
        print("2. Test a voice input against reference")
        print("3. Reprocess dataset + rebuild reference")
        print("4. Exit")

        choice = input("\nSelect an option: ")

        if choice == "1":
            add_dataset_sample()
        elif choice == "2":
            test_input()
        elif choice == "3":
            reprocess_dataset()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid option, try again.")


if __name__ == "__main__":
    main()