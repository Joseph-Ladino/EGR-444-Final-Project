"""
Turns detections from the bin model (bin_data/runs/train24/weights/best.onnx) into the
same result dicts that labelocr.read_and_classify_labels returns, so pipeline.py can use
them unchanged:

    {"bin_id": "bin_res_470R", "label": "resistor_470", "bbox": (x1, y1, x2, y2),
     "center_px": (cx, cy), "conf": 0.93}

The bin model already predicts which bin each box is, so no OCR is needed. Its class
names (e.g. "capacitor_0.47uF_50V") are matched to the IDs in BIN_IDS.txt
(e.g. "bin_cap_0_47u_50v") by component type and value, not by spelling.
"""
import ast
import re

_MULT = {"": 1, "R": 1, "K": 1e3, "M": 1e6}


def _num(s):
    return round(float(s.replace("_", ".")), 6)


def _key_from_bin_id(bin_id):
    m = re.fullmatch(r"bin_res_(\d+(?:_\d+)?)([RKM])", bin_id)
    if m:
        return ("res", _num(m.group(1)) * _MULT[m.group(2)])
    m = re.fullmatch(r"bin_cap_(\d+(?:_\d+)?)u_(\d+)v", bin_id)
    if m:
        return ("cap", _num(m.group(1)), int(m.group(2)))
    return None


def _key_from_class_name(name):
    m = re.fullmatch(r"resistor_(\d+(?:\.\d+)?)([KM]?)", name, re.IGNORECASE)
    if m:
        return ("res", _num(m.group(1)) * _MULT[m.group(2).upper()])
    m = re.fullmatch(r"capacitor_(\d+(?:\.\d+)?)uF_(\d+)V", name, re.IGNORECASE)
    if m:
        return ("cap", _num(m.group(1)), int(m.group(2)))
    return None


class BinMapper:
    """Maps the bin model's class ids to BIN_IDS.txt ids. Class names are read from the
    .onnx file itself, so data.yaml is not needed on the Pi."""

    def __init__(self, onnx_session, bin_ids_path="./audio/data/BIN_IDS.txt"):
        names = ast.literal_eval(onnx_session.get_modelmeta().custom_metadata_map["names"])
        with open(bin_ids_path) as f:
            bin_ids = [line.strip() for line in f if line.strip()]
        by_key = {_key_from_bin_id(b): b for b in bin_ids if _key_from_bin_id(b)}

        self.names = {int(i): n for i, n in names.items()}
        self.to_bin_id = {}
        for cid, name in self.names.items():
            key = _key_from_class_name(name)
            if key in by_key:
                self.to_bin_id[cid] = by_key[key]
        missing = [n for c, n in self.names.items() if c not in self.to_bin_id]
        if missing:
            print(f"[BinMapper] no BIN_IDS.txt match for: {missing}")


def bins_from_detections(detections, mapper):
    """detections: output of ONNXDetector.detect() run with the bin model.
    Returns one result per bin (highest-confidence box if a bin is detected twice)."""
    best = {}
    for d in detections:
        bin_id = mapper.to_bin_id.get(d["class_id"])
        if bin_id is None:
            continue
        if bin_id in best and best[bin_id]["conf"] >= d["conf"]:
            continue
        x1, y1, x2, y2 = d["bbox"]
        best[bin_id] = {
            "bin_id": bin_id,
            "label": mapper.names[d["class_id"]],
            "bbox": (x1, y1, x2, y2),
            "center_px": ((x1 + x2) // 2, (y1 + y2) // 2),
            "conf": d["conf"],
        }
    return list(best.values())
