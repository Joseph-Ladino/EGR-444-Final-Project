import re
import torch
from .dataset import encode
from .model import build_model

# Action verbs and Whisper STT variants observed in training commands
COMMAND_VERBS = {"pick", "grab", "get", "pull", "hand", "find", "give", "catch", "fetch", "graph", "need", "can", "gab", "pitch"}

# Resistor cues and common STT mishearings 
RES_WORDS = {"resistor", "resistors", "ohm", "ohms", "homes", "kilo", "kay", "meg", "mega", "million"}

# Capacitor / voltage cues and STT variants 
CAP_WORDS = {"capacitor", "capacitors", "micro", "mikes", "mike", "microfarad", "microfarads", "microcapac", "farads", "uf", "eff", "mf", "volt", "volts", "vee"}

def _fallback(status: str, label: str, confidence: float) -> dict:
    # Always clear bin_id on fallback so hardware never receives an unapproved target
    return {"status": status, "bin_id": None, "label": label, "confidence": confidence}

class IntentPredictor:
    def __init__(self, ckpt_path: str = "tcn_bin_classifier.pt", threshold: float = 0.80) -> None:
        self.threshold = threshold
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.vocab = ckpt["char_to_idx"]
        self.labels = ckpt["idx_to_label"]
        self.max_len = ckpt["cfg"]["max_len"]
        self.model = build_model(len(self.vocab), len(self.labels), ckpt["cfg"])
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    def _type_mismatch(self, words: set[str], label: str) -> bool:
        # Block cross-type mismatches when one component word is spoken without the other
        has_res, has_cap = bool(words & RES_WORDS), bool(words & CAP_WORDS)
        return (has_cap and not has_res and label.startswith("bin_res_")) or (has_res and not has_cap and label.startswith("bin_cap_"))

    def predict(self, text: str, min_confidence: float | None = None) -> dict:
        cutoff = self.threshold if min_confidence is None else float(min_confidence)
        words = set(re.findall(r"[a-z0-9]+", text.lower()))

        # Empty or whitespace-only transcript never maps to a bin
        if not words:
            return _fallback("FALLBACK_NONE", "NONE", 0.0)

        x = torch.as_tensor(encode(text, self.vocab, self.max_len), dtype=torch.long).unsqueeze(0)

        with torch.inference_mode():
            probs = torch.softmax(self.model(x)[0], dim=-1)
            conf, idx = probs.max(dim=-1)

        label, confidence = self.labels[idx.item()], round(conf.item(), 4)

        if label == "NONE":
            return _fallback("FALLBACK_NONE", "NONE", confidence)
        # Require at least one command verb
        if not (words & COMMAND_VERBS):
            return _fallback("FALLBACK_NO_VERB", label, confidence)
        # Enforce minimum softmax confidence threshold 
        if confidence < cutoff:
            return _fallback("FALLBACK_LOW_CONF", label, confidence)
        # Reject conflicting resistor vs. capacitor predictions
        if self._type_mismatch(words, label):
            return _fallback("FALLBACK_TYPE_MISMATCH", label, confidence)
        return {"status": "OK", "bin_id": label, "label": label, "confidence": confidence}