import os
import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np
from generate_spectrogram import create_spectrogram


# ================================
# Recording Parameters
# ================================

SAMPLE_RATE = 44100
DURATION = 2


# ================================
# Project Paths
# ================================

project_folder = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

dataset_folder = os.path.join(project_folder, "dataset", "SriLankan")

os.makedirs(dataset_folder, exist_ok=True)


# ================================
# Get Speaker Details
# ================================

speaker = input("Enter speaker name: ")
sample_number = input("Enter sample number: ")

file_name = speaker + "_" + sample_number

wav_path = os.path.join(dataset_folder, file_name + ".wav")
image_path = os.path.join(dataset_folder, file_name + ".png")


# ================================
# Record Audio
# ================================

print("\nGet ready...")
input("Press ENTER and say 'Hello' ")

print("Recording...")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1
)

sd.wait()

print("Recording completed")

audio = np.squeeze(audio)

write(wav_path, SAMPLE_RATE, audio)

print("Saved:")
print(wav_path)


# ================================
# Generate Spectrogram (reuses the same function as test input)
# ================================

create_spectrogram(wav_path, image_path)

print("\nDataset creation completed!")