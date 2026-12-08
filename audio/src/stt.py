from faster_whisper import WhisperModel

# Help Whisper catch bin/component terms and ignore random noise
DOMAIN_PROMPT = "Electronics bin picking commands: pick, grab, get, bin, resistor, capacitor, 1k, 1.5k, 3.3k, 3.3r, 4.7k, 4.7r, 10k, 10r, 47r, 680r, 1000u, 2200u, 16v, 50v, ohm, farad, volt, micro, milli, kilo, mega."

class SpeechTranscriber:
    def __init__(self, model_size: str = "base.en", device: str = "cpu", compute_type: str = "int8", initial_prompt: str = DOMAIN_PROMPT) -> None:
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.initial_prompt = initial_prompt

    def transcribe(self, audio_path: str) -> str:
        segments, _ = self.model.transcribe(audio_path, language="en", initial_prompt=self.initial_prompt)
        return " ".join(seg.text.strip() for seg in segments).strip(" .!?,").lower() 
