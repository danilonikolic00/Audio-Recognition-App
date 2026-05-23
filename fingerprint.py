import numpy as np
import librosa
from scipy.ndimage import maximum_filter

def create_fingerprints(audio, sr):
    # STFT
    S = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512))
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    # Peak detection
    peaks = maximum_filter(S_db, size=(10, 10)) == S_db
    freq_bins, time_bins = np.where(peaks)
    
    # filtriramo slabije peakove
    peaks_list = [(t, f) for t, f in zip(time_bins, freq_bins) if S_db[f, t] > -40]

    fan_value = 10  # više parova po peak-u
    fingerprints = []

    for i in range(len(peaks_list)):
        t1, f1 = peaks_list[i]
        for j in range(1, fan_value):
            if i + j < len(peaks_list):
                t2, f2 = peaks_list[i + j]
                dt = t2 - t1
                if 1 <= dt <= 200:
                    h = hash((f1, f2, dt))
                    fingerprints.append((h, t1))
    return fingerprints
