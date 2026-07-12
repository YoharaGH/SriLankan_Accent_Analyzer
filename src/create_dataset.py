import os
import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt


# ================================
# Recording Parameters
# ================================

SAMPLE_RATE = 44100
DURATION = 2        # seconds


# ================================
# Project Paths
# ================================

project_folder = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

dataset_folder = os.path.join(
    project_folder,
    "dataset",
    "SriLankan"
)


# Create folder if not existing

os.makedirs(dataset_folder, exist_ok=True)



# ================================
# Get Speaker Details
# ================================

speaker = input(
    "Enter speaker name: "
)

sample_number = input(
    "Enter sample number: "
)


file_name = speaker + "_" + sample_number


wav_path = os.path.join(
    dataset_folder,
    file_name + ".wav"
)


image_path = os.path.join(
    dataset_folder,
    file_name + ".png"
)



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



# Convert to correct format

audio = np.squeeze(audio)


# Save wav

write(
    wav_path,
    SAMPLE_RATE,
    audio
)


print("Saved:")
print(wav_path)



# ================================
# Generate Spectrogram
# ================================

y, sr = librosa.load(
    wav_path,
    sr=SAMPLE_RATE
)


# Short Time Fourier Transform

D = librosa.stft(
    y,
    n_fft=2048,
    hop_length=512
)


# Convert amplitude to dB

S_db = librosa.amplitude_to_db(
    np.abs(D),
    ref=np.max
)



# ================================
# Save Spectrogram Image
# ================================

plt.figure(
    figsize=(6,4)
)


librosa.display.specshow(
    S_db,
    sr=sr,
    hop_length=512,
    x_axis=None,
    y_axis=None
)


plt.axis("off")

plt.tight_layout(
    pad=0
)


plt.savefig(
    image_path,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0
)


plt.close()



print("Spectrogram saved:")
print(image_path)


print("\nDataset creation completed!")