import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np



# =====================================
# Spectrogram Parameters
# =====================================

SAMPLE_RATE = 44100

N_FFT = 2048

HOP_LENGTH = 512



# =====================================
# Function
# =====================================

def create_spectrogram(
        audio_path,
        output_path
):


    # -------------------------------
    # Load audio
    # -------------------------------

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE
    )



    # -------------------------------
    # Short Time Fourier Transform
    # -------------------------------

    D = librosa.stft(
        y,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )



    # -------------------------------
    # Convert amplitude to dB
    # -------------------------------

    S_db = librosa.amplitude_to_db(
        abs(D),
        ref=np.max
    )



    # -------------------------------
    # Create image
    # -------------------------------

    plt.figure(
        figsize=(6,4)
    )


    librosa.display.specshow(
        S_db,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis=None,
        y_axis=None
    )


    plt.axis("off")


    plt.tight_layout(
        pad=0
    )



    # -------------------------------
    # Save image
    # -------------------------------

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0
    )


    plt.close()



    print("Spectrogram created:")
    print(output_path)





# =====================================
# Testing
# =====================================

if __name__ == "__main__":


    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )


    audio_file = os.path.join(
        project_folder,
        "test_input",
        "input.wav"
    )


    output_file = os.path.join(
        project_folder,
        "test_input",
        "input.png"
    )


    create_spectrogram(
        audio_file,
        output_file
    )