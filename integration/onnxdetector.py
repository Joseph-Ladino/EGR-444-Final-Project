import cv2
import numpy as np
import onnxruntime as ort

class ONNXDetector:
    def __init__(self, model_path, imgsz=640, conf_thresh=0.4):
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh

        # Pin threads to the Pi 4B's 4 cores
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _letterbox(self, image):
        """Resize keeping aspect ratio and pad to (imgsz, imgsz)."""
        h, w = image.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))

        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.imgsz - nw) // 2
        pad_y = (self.imgsz - nh) // 2

        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        return canvas, scale, pad_x, pad_y

    def detect(self, frame):
        h, w = frame.shape[:2]
        img, scale, pad_x, pad_y = self._letterbox(frame)

        # BGR -> RGB, HWC -> CHW, normalize [0, 1], add batch dim
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        # With nms=True, output shape is (1, max_det, 6): [x1, y1, x2, y2, conf, cls]
        preds = self.session.run(None, {self.input_name: blob})[0][0]

        boxes = []
        for x1, y1, x2, y2, conf, cls_id in preds:
            if conf < self.conf_thresh:
                continue

            # Undo letterbox padding and scale back to original frame coords
            x1 = max(0, int((x1 - pad_x) / scale))
            y1 = max(0, int((y1 - pad_y) / scale))
            x2 = min(w, int((x2 - pad_x) / scale))
            y2 = min(h, int((y2 - pad_y) / scale))

            boxes.append({
                "bbox": (x1, y1, x2, y2),
                "conf": float(conf),
                "class_id": int(cls_id),
            })

        return boxes
