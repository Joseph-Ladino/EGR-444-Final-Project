from pathlib import Path

import re

import numpy as np


SAME_LINE_GAP = 0.9     # max horizontal gap between words on the same line
LINE_STACK_GAP = 0.7    # max vertical gap between line 1 and line 2 of a label
MIN_VERT_OVERLAP = 0.5  # words on the same line must share this much height
MIN_HORZ_OVERLAP = 0.2  # stacked lines must overlap horizontally this much (of the narrower one)
MAX_HEIGHT_RATIO = 2.2  # don't join text of very different sizes
MIN_WORDS = 2           # drop groups with fewer words (removes stray detections like brand logos)
PAD = 0.15              # pad merged box by this * median text height


def _should_merge(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ah, bh = ay2 - ay1, by2 - by1
    aw, bw = ax2 - ax1, bx2 - bx1
    h = min(ah, bh)
    if h <= 0 or max(ah, bh) / h > MAX_HEIGHT_RATIO:
        return False

    # positive = gap, negative = overlap
    gap_x = max(bx1 - ax2, ax1 - bx2)
    gap_y = max(by1 - ay2, ay1 - by2)
    vert_overlap = min(ay2, by2) - max(ay1, by1)
    horz_overlap = min(ax2, bx2) - max(ax1, bx1)

    # boxes already overlapping
    if gap_x < 0 and gap_y < 0:
        return True
    # words next to each other on the same line
    if vert_overlap > MIN_VERT_OVERLAP * h and gap_x < SAME_LINE_GAP * h:
        return True
    # stacked lines of text
    if horz_overlap > MIN_HORZ_OVERLAP * min(aw, bw) and gap_y < LINE_STACK_GAP * h:
        return True
    return False


def merge_boxes(boxes, confs=None):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    n = len(boxes)
    if n == 0:
        return []
    confs = np.ones(n) if confs is None else np.asarray(confs, dtype=float)

    # union-find
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _should_merge(boxes[i], boxes[j]):
                parent[find(i)] = find(j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    merged = []
    for members in groups.values():
        g = boxes[members]

        if _count_distinct(g) < MIN_WORDS:
            continue
        pad = PAD * float(np.median(g[:, 3] - g[:, 1]))
        merged.append({
            "box": [g[:, 0].min() - pad, g[:, 1].min() - pad,
                    g[:, 2].max() + pad, g[:, 3].max() + pad],
            "conf": float(confs[members].mean()),
            "members": members,
        })
    return merged


def _count_distinct(g, iou_thr=0.5):
    kept = []
    for b in g:
        if all(_iou(b, k) < iou_thr for k in kept):
            kept.append(b)
    return len(kept)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0




def _norm_num(s):
    s = s.replace(",", ".").replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    try:
        v = float(s)
    except ValueError:
        return None
    return f"{v:g}"


def parse_label_text(text):
    t = text.replace("Ω", " ohm ").replace("µ", "u").replace("μ", "u")
    low = t.lower()
    compact = re.sub(r"\s+", "", low)

    is_cap = "cap" in compact or "uf" in compact or re.search(r"\d\s*v\b", low)
    is_res = "res" in compact or "ohm" in compact or "0hm" in compact

    if is_cap and not ("ohm" in compact or "0hm" in compact):
        m_val = re.search(r"([0-9oOlI.,]+)\s*u\s*f", low)
        m_v = re.search(r"([0-9oOlI]+)\s*v\b", low)
        if m_val and m_v:
            val, volt = _norm_num(m_val.group(1)), _norm_num(m_v.group(1))
            if val and volt:
                return f"capacitor_{val}uF_{volt}V"
    elif is_res:
        m = re.search(r"([0-9oOlI.,]+)\s*([km])?\s*[o0]hm", t, re.IGNORECASE)
        if m:
            val = _norm_num(m.group(1))
            if val:
                suffix = (m.group(2) or "").upper()
                return f"resistor_{val}{suffix}"
    return None


def load_class_map(data_yaml):
    import yaml
    names = yaml.safe_load(Path(data_yaml).read_text())["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {str(v).lower(): int(k) for k, v in names.items()}, names


def text_to_class(text, name_to_id):
    import difflib
    key = parse_label_text(text)
    if key and key.lower() in name_to_id:
        return name_to_id[key.lower()], key
    guess = key or re.sub(r"\s+", "_", text.lower())
    close = difflib.get_close_matches(guess.lower(), name_to_id.keys(), n=1, cutoff=0.85)
    if close:
        return name_to_id[close[0]], close[0]
    return None, key


def to_yolo_lines(merged, img_w, img_h):
    lines = []
    for m in merged:
        cls = m.get("cls")
        if cls is None:
            continue  # unreadable label
        x1, y1, x2, y2 = m["box"]
        x1, x2 = np.clip([x1, x2], 0, img_w)
        y1, y2 = np.clip([y1, y2], 0, img_h)
        cx, cy = (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h
        w, h = (x2 - x1) / img_w, (y2 - y1) / img_h
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def main(source="./jpgs",
         data_yaml="bin_data/configs/data.yaml",
         labels_out="bin_data/labels/train",
         preview_out="bin_data/runs/merged_preview",
         weights="bin_data/best.pt"):
    import cv2
    import easyocr
    from ultralytics import YOLO

    name_to_id, names = load_class_map(data_yaml)
    reader = easyocr.Reader(["en"], gpu=True)
    model = YOLO(weights)

    labels_dir, preview_dir = Path(labels_out), Path(preview_out)
    labels_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    review = []

    results = model.predict(source=source, conf=0.25, iou=0.4,
                            device="0", stream=True, verbose=False)
    for r in results:
        img = r.orig_img
        h, w = img.shape[:2]
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        merged = merge_boxes(boxes, confs)
        stem = Path(r.path).stem

        for m in merged:
            x1, y1, x2, y2 = [int(v) for v in np.clip(m["box"], 0, [w, h, w, h])]
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                m["cls"], m["text"] = None, ""
                continue
            # upscale small/far crops so OCR has enough pixels
            scale = max(1.0, 64 / crop.shape[0])
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            text = " ".join(reader.readtext(crop, detail=0, paragraph=True))
            m["text"] = text
            m["cls"], m["name"] = text_to_class(text, name_to_id)
            if m["cls"] is None:
                review.append(f"{stem}\t{x1},{y1},{x2},{y2}\t{text!r}")

        (labels_dir / f"{stem}.txt").write_text("\n".join(to_yolo_lines(merged, w, h)))

        # preview only
        vis = img.copy()
        for b in boxes:
            cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (160, 160, 160), 1)
        for m in merged:
            x1, y1, x2, y2 = map(int, m["box"])
            ok = m.get("cls") is not None
            color = (0, 200, 0) if ok else (0, 0, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(vis, m["name"] if ok else "??? " + m.get("text", ""),
                        (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite(str(preview_dir / f"{stem}.jpg"), vis)

        n_ok = sum(m.get("cls") is not None for m in merged)
        print(f"{stem}: {len(boxes)} word boxes -> {len(merged)} labels ({n_ok} classified)")

    (preview_dir / "needs_review.txt").write_text("\n".join(review))
    print(f"\n{len(review)} labels could not be read -- see {preview_dir / 'needs_review.txt'}")


if __name__ == "__main__":
    main(source="./bin_data/images/train", labels_out="./bin_data/labels/train")
    main(source="./bin_data/images/val",   labels_out="./bin_data/labels/val",
         preview_out="./runs/merged_preview_val")