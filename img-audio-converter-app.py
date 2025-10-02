"""
Image↔Audio Converter (Streamlit) — 30s Musical Edition (Patch 1: robust ADSR)
...
"""
import io
import wave
from typing import Tuple
import numpy as np
from PIL import Image
import streamlit as st

SR = 44100
MAX_DURATION = 30.0
IMG_W = IMG_H = 600

GRID_COLS = 30
GRID_ROWS = 30
TILE_W = IMG_W // GRID_COLS
TILE_H = IMG_H // GRID_ROWS
NUM_SLICES = GRID_COLS * GRID_ROWS

SLICE_DUR = MAX_DURATION / NUM_SLICES
SAMPLES_PER_SLICE = int(SR * SLICE_DUR)

PENTA_DEGREES = np.array([0,2,4,7,9])
BASE_MIDI = 48

def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))

def _read_wav_bytes(wav_bytes: bytes):
    with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError("Only 16-bit PCM WAV supported.")
        pcm = wf.readframes(n_frames)
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels == 2:
        audio = audio.reshape(-1,2).mean(axis=1)
    return audio, framerate

def _write_wav_bytes(audio: np.ndarray, sample_rate: int = SR) -> bytes:
    audio = np.nan_to_num(audio)
    audio = np.clip(audio, -1.0, 1.0)
    int16 = (audio * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buf.getvalue()

def _normalize(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    v = np.asarray(v)
    minv, maxv = float(np.min(v)), float(np.max(v))
    if maxv - minv < eps:
        return np.zeros_like(v)
    return (v - minv) / (maxv - minv)

def _adsr(n: int, sr: int, a=0.005, d=0.010, s=0.7, r=0.005) -> np.ndarray:
    A = min(int(a*sr), n)
    D = min(int(d*sr), max(0, n - A))
    R = min(int(r*sr), max(0, n - A - D))
    S = max(0, n - (A + D + R))
    env = np.zeros(n, dtype=np.float32)
    i = 0
    if A > 0:
        env[i:i+A] = np.linspace(0.0, 1.0, A, endpoint=False, dtype=np.float32); i += A
    if D > 0:
        env[i:i+D] = np.linspace(1.0, s, D, endpoint=False, dtype=np.float32); i += D
    if S > 0:
        env[i:i+S] = s; i += S
    if R > 0:
        env[i:i+R] = np.linspace(s, 0.0, R, endpoint=True, dtype=np.float32); i += R
    if i < n:
        env[i:] = 0.0
    return env

def _harmonic_tone(freq: float, length: int, sr: int, phase: float, timbre: float, vibrato_rate=5.0, vibrato_depth=0.003):
    t = (np.arange(length, dtype=np.float32) / sr)
    vib = 1.0 + vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)
    w = np.zeros(length, dtype=np.float32)
    h1 = 1.0; h2 = 0.4 + 0.4 * timbre; h3 = 0.2 * timbre
    amps = np.array([h1, h2, h3], dtype=np.float32); amps /= (np.sum(amps) + 1e-9)
    ph = phase
    for k, a in enumerate(amps, start=1):
        f_k = freq * k
        phase_inc = 2 * np.pi * f_k * vib / sr
        phi = ph + np.cumsum(phase_inc).astype(np.float32)
        w += a * np.sin(phi)
    ph = (ph + 2 * np.pi * freq * (length / sr)) % (2 * np.pi)
    return w, ph

def _quantize_to_pentatonic(val01: float, octave_span=(0,4)) -> float:
    oct_lo, oct_hi = octave_span
    total_steps = (oct_hi - oct_lo + 1) * len(PENTA_DEGREES)
    idx = int(np.clip(val01 * total_steps, 0, total_steps - 1))
    oct_off = idx // len(PENTA_DEGREES)
    deg = PENTA_DEGREES[idx % len(PENTA_DEGREES)]
    midi = BASE_MIDI + 12 * (oct_lo + oct_off) + deg
    return midi_to_hz(midi)

def image_to_audio(img: Image.Image, duration: float = MAX_DURATION, sr: int = SR) -> np.ndarray:
    duration = min(duration, MAX_DURATION)
    img = img.convert('RGB').resize((IMG_W, IMG_H), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    pitches, amps, timbres = [], [], []
    for cx in range(GRID_COLS):
        x0, x1 = cx * TILE_W, (cx + 1) * TILE_W
        for ry in range(GRID_ROWS):
            y0, y1 = ry * TILE_H, (ry + 1) * TILE_H
            tile = arr[y0:y1, x0:x1, :]
            R, G, B = float(np.mean(tile[:,:,0])), float(np.mean(tile[:,:,1])), float(np.mean(tile[:,:,2]))
            lum = 0.2126*R + 0.7152*G + 0.0722*B
            total = R + G + B + 1e-9
            r_ratio, g_ratio, b_ratio = R/total, G/total, B/total
            hue_proxy = (r_ratio*0.0 + g_ratio*0.5 + b_ratio*1.0)
            freq = _quantize_to_pentatonic(hue_proxy, octave_span=(0,4))
            amp = np.sqrt(lum) * 0.9
            timbre = np.clip(b_ratio, 0.0, 1.0)
            pitches.append(freq); amps.append(amp); timbres.append(timbre)
    pitches, amps, timbres = map(np.array, (pitches, amps, timbres))
    total_samples = int(sr * duration)
    out = np.zeros(total_samples + SAMPLES_PER_SLICE, dtype=np.float32)
    phase = 0.0
    xfade = int(0.010 * sr)
    fade_in = np.linspace(0, 1, xfade, dtype=np.float32); fade_out = fade_in[::-1]
    for i in range(NUM_SLICES):
        start = i * SAMPLES_PER_SLICE
        if start >= total_samples: break
        length = min(SAMPLES_PER_SLICE, total_samples - start)
        tone, phase = _harmonic_tone(pitches[i], length, sr, phase, timbres[i])
        env = _adsr(length, sr)
        slice_wave = amps[i] * tone * env
        if i > 0 and xfade > 0:
            x0 = max(0, start); x1 = min(start + xfade, total_samples)
            n = max(0, x1 - x0)
            if n > 0:
                out[x0:x1] = out[x0:x1] * fade_out[:n] + slice_wave[:n] * fade_in[:n]
                out[x1:start+length] = slice_wave[n:length]
            else:
                out[start:start+length] = slice_wave[:length]
        else:
            out[start:start+length] = slice_wave[:length]
    if np.max(np.abs(out)) > 1e-9:
        out = out / np.max(np.abs(out))
    return out[:total_samples].astype(np.float32)

def audio_to_image(audio: np.ndarray, sr: int) -> Image.Image:
    target_len = int(SR * MAX_DURATION)
    if sr != SR:
        x_old = np.linspace(0, 1, num=audio.shape[0], endpoint=False)
        x_new = np.linspace(0, 1, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    else:
        if audio.shape[0] < target_len:
            audio = np.pad(audio, (0, target_len - audio.shape[0]))
        else:
            audio = audio[:target_len]
    total_needed = NUM_SLICES * SAMPLES_PER_SLICE
    if audio.shape[0] < total_needed:
        audio = np.pad(audio, (0, total_needed - audio.shape[0]))
    else:
        audio = audio[:total_needed]
    slices = audio.reshape(NUM_SLICES, SAMPLES_PER_SLICE)
    nfft = 2048
    freqs = np.fft.rfftfreq(nfft, d=1.0 / SR)
    def band_mask(f_lo, f_hi): return (freqs >= f_lo) & (freqs < f_hi)
    m_low, m_mid, m_high = band_mask(20, 400), band_mask(400, 2000), band_mask(2000, 8000)
    window = np.hanning(SAMPLES_PER_SLICE)
    R, G, B = [], [], []
    for sl in slices:
        x = sl * window; X = np.fft.rfft(x, n=nfft); mag = np.abs(X)
        R.append(float(mag[m_low].mean() if m_low.any() else 0.0))
        G.append(float(mag[m_mid].mean() if m_mid.any() else 0.0))
        B.append(float(mag[m_high].mean() if m_high.any() else 0.0))
    R, G, B = map(_normalize, (np.array(R), np.array(G), np.array(B)))
    img_arr = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    idx = 0
    for cx in range(GRID_COLS):
        x0, x1 = cx * TILE_W, (cx + 1) * TILE_W
        for ry in range(GRID_ROWS):
            y0, y1 = ry * TILE_H, (ry + 1) * TILE_H
            r, g, b = int(R[idx] * 255), int(G[idx] * 255), int(B[idx] * 255)
            img_arr[y0:y1, x0:x1, :] = (r, g, b)
            idx += 1
            if idx >= NUM_SLICES: break
    return Image.fromarray(img_arr, mode='RGB')

# UI
st.set_page_config(page_title="Image ↔ Audio (up to 30s)", page_icon="🎵", layout="centered")
st.title("🎵 Image ↔ Audio Converter — 30s, Musical Mode")
mode = st.tabs(["Image → Audio (WAV)", "Audio → Image (600×600)"])
with mode[0]:
    st.subheader("Image → up to 30s Audio (instrument‑like)")
    img_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
    duration = st.slider("Output duration (seconds)", min_value=5, max_value=30, value=30, step=5)
    if img_file is not None:
        img = Image.open(img_file)
        st.image(img, caption="Input image (resized to 600×600 internally)", use_column_width=True)
        if st.button("Convert to WAV"):
            audio = image_to_audio(img, duration=float(duration), sr=SR)
            wav_bytes = _write_wav_bytes(audio, sample_rate=SR)
            st.audio(wav_bytes, format='audio/wav')
            st.download_button("Download WAV", data=wav_bytes, file_name="image_to_audio.wav", mime="audio/wav")
with mode[1]:
    st.subheader("Audio → 600×600 Image (column‑major raster)")
    wav_file = st.file_uploader("Upload a WAV (≤30s, 16‑bit PCM preferred)", type=["wav"])
    if wav_file is not None:
        try:
            data = wav_file.read()
            audio, sr = _read_wav_bytes(data)
            img = audio_to_image(audio, sr)
            st.image(img, caption="Reconstructed image (30×30 tiles; top→bottom, left→right)", use_column_width=True)
            buf = io.BytesIO(); img.save(buf, format='PNG')
            st.download_button("Download PNG (600×600)", data=buf.getvalue(), file_name="audio_to_image.png", mime="image/png")
            st.audio(data, format='audio/wav')
        except Exception as e:
            st.error(f"Could not read WAV: {e}")
