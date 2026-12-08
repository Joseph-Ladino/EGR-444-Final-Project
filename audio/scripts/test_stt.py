import sys
from src.predict import IntentPredictor 
from src.stt import SpeechTranscriber

CKPT_PATH = "checkpoints/encoder2_best.pt"
THRESHOLD = 0.80 

def record_wav(out_path: str, seconds: int = 3, sample_rate: int = 16000) -> str:
    from pathlib import Path
    import sounddevice as sd
    from scipy.io.wavfile import write

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True) # Create parent directories if they dont exist
    print(f"Recording {seconds}s... speak now.")

    # Record 1-channel float32 audio at 16 kHz for Whisper
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()

    # Scale [-1.0, 1.0] samples to 16-bit PCM for WAV export
    pcm16 = (audio * 32767).clip(-32768, 32767).astype("int16")
    write(dest, sample_rate, pcm16)
    return str(dest)

def main() -> None:
    # Require either --record or a path to an existing WAV file
    if len(sys.argv) < 2:
        print("Usage: python3 -m scripts.test_stt --record [seconds] | path/to/audio.wav")
        return

    # Choose between live microphone and pre-recorded file
    if sys.argv[1] == "--record":
        secs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        audio_path = record_wav("samples/mic_test.wav", seconds=secs)
    else:
        audio_path = sys.argv[1]

    # Transcribe speech to text first, then run the single gated intent predictor
    stt = SpeechTranscriber(model_size="tiny.en", device="cpu", compute_type="int8")
    predictor = IntentPredictor(CKPT_PATH, threshold=THRESHOLD)
    transcript = stt.transcribe(audio_path)
    result = predictor.predict(transcript)

    # Print inputs and final gated output
    print(f"Audio      : {audio_path}")
    print(f"Transcript : {transcript!r}")
    print(f"Intent     : {result}")

if __name__ == "__main__":
    main()