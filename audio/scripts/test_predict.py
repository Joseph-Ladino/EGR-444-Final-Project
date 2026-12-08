# This script can be used as a quick test when no audio recording or loading Whisper is needed
from src.predict import IntentPredictor

CKPT_PATH = "tcn_bin_classifier.pt"
THRESHOLD = 0.80 # min confidence for prediction to pass gating

# Sample phrases paired with expected outcome
CASES = [
    ("pick bin 1", "OK"),
    ("grab the 1k resistor bin", "OK"),
    ("get bin 4", "FALLBACK"),
    ("uh bin 1", "FALLBACK"),
    ("um pick bin three uh", "OK"),
    ("bin", "FALLBACK"),
    ("pick the", "FALLBACK"),
    ("uh like bin two", "FALLBACK"),
    ("bin bin bin 1", "FALLBACK"),
    ("um wait no", "FALLBACK"),
    ("uh uh", "FALLBACK"),
    ("hello", "FALLBACK"),
    ("give me a m3 screw", "FALLBACK"),
    ("i need a 10 henry inductor", "FALLBACK"),
    ("pull the stop", "FALLBACK"),
]

def main() -> None:
    predictor = IntentPredictor(CKPT_PATH, threshold=THRESHOLD)
    passed = 0

    for text, expected in CASES:
        res = predictor.predict(text)
        actual = "OK" if res["status"] == "OK" else "FALLBACK" 
        ok = actual == expected
        passed += int(ok)
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {text!r} -> {res['status']} conf={res['confidence']:.4f}")

    print(f"\nPassed: {passed}/{len(CASES)} at threshold={THRESHOLD}")

if __name__ == "__main__":
    main()