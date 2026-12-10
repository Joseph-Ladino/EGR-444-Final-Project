import cv2
import re
from rapidocr import RapidOCR

ocr_engine = RapidOCR()

def boxes_are_close(b1, b2, pad_x=20, pad_y=25):
    """True if two boxes overlap after expanding them by (pad_x, pad_y) pixels."""
    return not (
        b1[2] + pad_x < b2[0] or
        b2[2] + pad_x < b1[0] or
        b1[3] + pad_y < b2[1] or
        b2[3] + pad_y < b1[1]
    )

def group_words_into_labels(detections, pad_x=20, pad_y=25):
    """Clusters word-level detections into label groups with merged pixel coords."""
    boxes = [d["bbox"] for d in detections]
    visited = [False] * len(boxes)
    groups = []

    for i in range(len(boxes)):
        if visited[i]:
            continue
        # BFS to find all connected word boxes on the same label
        queue = [i]
        visited[i] = True
        cluster = []

        while queue:
            curr = queue.pop(0)
            cluster.append(boxes[curr])
            for j in range(len(boxes)):
                if not visited[j] and boxes_are_close(boxes[curr], boxes[j], pad_x, pad_y):
                    visited[j] = True
                    queue.append(j)

        # Union box and center pixel for the whole label
        x1 = min(b[0] for b in cluster)
        y1 = min(b[1] for b in cluster)
        x2 = max(b[2] for b in cluster)
        y2 = max(b[3] for b in cluster)

        groups.append({
            "label_bbox": (x1, y1, x2, y2),
            "center_px": ((x1 + x2) // 2, (y1 + y2) // 2),
            "word_boxes": cluster,
        })

    return groups

def sort_reading_order(word_boxes, row_tol=15):
    """Sorts boxes top-to-bottom, grouping words on the same line left-to-right."""
    # Sort by vertical center first
    boxes = sorted(word_boxes, key=lambda b: (b[1] + b[3]) / 2)
    rows = []

    for box in boxes:
        cy = (box[1] + box[3]) / 2
        if not rows or abs(cy - rows[-1]["cy"]) > row_tol:
            rows.append({"cy": cy, "boxes": [box]})
        else:
            rows[-1]["boxes"].append(box)

    ordered = []
    for row in rows:
        ordered.extend(sorted(row["boxes"], key=lambda b: b[0]))
    return ordered


with open("./audio/data/BIN_IDS.txt") as f:
    VALID_BIN_IDS = {line.strip() for line in f if line.strip()}

# regex magic, don't question it don't change it nobody understands how this works
def parse_label_to_bin_id(label: str) -> str:
    clean = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", label)
    candidate = None

    if re.search(r"\bres", clean, re.IGNORECASE):
        m = re.search(r"(\d+(?:\.\d+)?)\s*([kKmM])?\s*(?:ohm|Ω|r|R)?\b", clean)
        if m:
            val = m.group(1).replace(".", "_")
            mult = m.group(2).upper() if m.group(2) else "R"
            candidate = f"bin_res_{val}{mult}"

    elif re.search(r"\bcap", clean, re.IGNORECASE):
        val_m = re.search(r"(\d+(?:\.\d+)?)\s*([uUµ])[fF]?\b", clean)
        volt_m = re.search(r"(\d+)\s*[vV]\b", clean)
        if val_m and volt_m:
            val = val_m.group(1).replace(".", "_")
            candidate = f"bin_cap_{val}u_{volt_m.group(1)}v"

    return candidate if candidate in VALID_BIN_IDS else None

def read_and_classify_labels(frame, detections, audio_model, min_conf=0.5):
    h, w = frame.shape[:2]
    groups = group_words_into_labels(detections)
    results = []

    for group in groups:
        words = []
        for x1, y1, x2, y2 in sort_reading_order(group["word_boxes"]):
            # Small padding so we don't clip the first/last letter
            crop = frame[max(0, y1 - 4):min(h, y2 + 4), max(0, x1 - 4):min(w, x2 + 4)]
            if crop.size == 0:
                continue

            res = ocr_engine(crop, use_det=False, use_cls=False, use_rec=True)
            if res and res.txts and res.scores[0] >= min_conf:
                words.append(res.txts[0].strip())

        full_label = " ".join(words)
        if not full_label:
            continue

        bin_id = parse_label_to_bin_id(full_label)

        if bin_id is not None:
            results.append({
                "bin_id": bin_id,
                "label": full_label,
                "bbox": group["label_bbox"],
                "center_px": group["center_px"],
            })

    return results
