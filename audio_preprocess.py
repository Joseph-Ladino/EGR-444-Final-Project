import wave
import numpy as np
import argparse

def clean_and_normalize_wav(path, target_peak=0.8, max_gain=20.0, trim_sec=0.25):
    with wave.open(path, "rb") as wf:
        params = wf.getparams()
        sr = wf.getframerate()
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)

    # 1. Trim I2S startup pop
    trim_samples = int(sr * trim_sec)
    if len(audio) > trim_samples:
        audio = audio[trim_samples:]

    # 2. High-pass filter at 100Hz (removes DC offset + sub-bass rumble)
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / sr)
    spec = np.fft.rfft(audio)
    spec[freqs < 100.0] = 0
    audio = np.fft.irfft(spec, n=len(audio))

    # 3. Normalize using 99.5th percentile so stray clicks don't cap gain
    ref_peak = np.percentile(np.abs(audio), 99.5)
    if ref_peak > 0:
        gain = min((target_peak * 32767.0) / ref_peak, max_gain)
        audio = np.clip(audio * gain, -32768, 32767).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setparams(params)
        wf.writeframes(audio.tobytes())


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--path", required=True)
	parser.add_argument("--target_peak", required=False, default=0.8)
	parser.add_argument("--max_gain", required=False, default=15.0)
	parser.add_argument("--trim_sec", required=False, default=0.25)
	args = parser.parse_args()

	clean_and_normalize_wav(args.path, float(args.target_peak), float(args.max_gain), float(args.trim_sec))
	print("DID THE THING")
