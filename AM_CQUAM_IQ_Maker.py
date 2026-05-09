#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May  9 16:47:20 2026

@author: drsdr
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample, butter, sosfiltfilt, bilinear

# --- CONFIGURATION FIELDS ---
INPUT_WAV = "audio.wav"
TARGET_SAMPLERATE = 250000

# Dynamic Filename: Includes 'float32' and the sample rate in the name
OUTPUT_IQ = f"cquam_signal_float32_{TARGET_SAMPLERATE}Hz.iq"

# Audio Processor Settings
USE_AGC = True                   
AGC_TARGET_DB = -12              
AGC_SPEED = 0.001                

USE_LIMITER = True               
LIMITER_THRESHOLD = -1.0         
LIMITER_ATTACK = 0.01            

# Filter/Mod Settings
USE_PREEMPHASIS = True           
LOW_CUTOFF = 50                  
HIGH_CUTOFF = 9500               
MOD_INDEX = 0.85                 
PILOT_LEVEL = 0.05               
# ----------------------------

def apply_agc_limiter(left, right, fs):
    gain = 1.0
    processed_l = np.zeros_like(left)
    processed_r = np.zeros_like(right)
    target_amp = 10**(AGC_TARGET_DB / 20)
    limit_amp = 10**(LIMITER_THRESHOLD / 20)

    for i in range(len(left)):
        peak = max(abs(left[i]), abs(right[i])) * gain
        if peak < target_amp:
            gain += AGC_SPEED * 0.1
        else:
            gain -= AGC_SPEED
        if peak > limit_amp:
            gain = min(gain, limit_amp / (peak / gain))

        processed_l[i] = left[i] * gain
        processed_r[i] = right[i] * gain

    return np.tanh(processed_l), np.tanh(processed_r)

def apply_nrsc_preemphasis(data, fs):
    f_pole, f_zero = 2122.0, 8700.0
    b, a = [1 / (2 * np.pi * f_zero), 1], [1 / (2 * np.pi * f_pole), 1]
    bd, ad = bilinear(b, a, fs)
    from scipy.signal import tf2sos
    sos = tf2sos(bd, ad)
    return sosfiltfilt(sos, data)

def create_cquam_iq():
    print(f"Reading {INPUT_WAV}...")
    fs_orig, data = wavfile.read(INPUT_WAV)
    if len(data.shape) != 2: raise ValueError("Stereo WAV required.")
    
    left = data[:, 0].astype(np.float32) / 32768.0
    right = data[:, 1].astype(np.float32) / 32768.0

    nyq = 0.5 * fs_orig
    sos = butter(8, [LOW_CUTOFF/nyq, HIGH_CUTOFF/nyq], btype='band', output='sos')
    left, right = sosfiltfilt(sos, left), sosfiltfilt(sos, right)
    
    if USE_PREEMPHASIS:
        left, right = apply_nrsc_preemphasis(left, fs_orig), apply_nrsc_preemphasis(right, fs_orig)

    if USE_AGC or USE_LIMITER:
        left, right = apply_agc_limiter(left, right, fs_orig)

    if fs_orig != TARGET_SAMPLERATE:
        num = int(len(left) * TARGET_SAMPLERATE / fs_orig)
        left, right = resample(left, num), resample(right, num)

    m, s = (left + right) * MOD_INDEX, (left - right) * MOD_INDEX
    t = np.arange(len(s)) / TARGET_SAMPLERATE
    s += PILOT_LEVEL * np.sin(2 * np.pi * 25 * t)

    i_raw, q_raw = 1.0 + m, s
    mag = np.sqrt(i_raw**2 + q_raw**2)
    i_f, q_f = (i_raw / mag).astype(np.float32), (q_raw / mag).astype(np.float32)

    iq = np.empty(i_f.size * 2, dtype=np.float32)
    iq[0::2], iq[1::2] = i_f, q_f
    iq.tofile(OUTPUT_IQ)
    print(f"✅ Success! Created: {OUTPUT_IQ}")

if __name__ == "__main__":
    create_cquam_iq()
