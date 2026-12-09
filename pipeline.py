import subprocess
import json
import numpy as np
import cv2

from audio.src.predict import IntentPredictor
from onnxdetector import ONNXDetector
from labelocr import read_and_classify_labels

WAKEWORD_COMMAND = ["bash", "./stream_wakeword.sh"]

AUDIO_RECORD_DURATION = 5 # seconds
AUDIO_RECORD_COMMAND = ["arecord", "-r", "16000", "-f", "S16_LE", "-d", str(AUDIO_RECORD_DURATION), "./recordings/command.wav"]

AUDIO_STT_COMMAND = ["bash", "./speech_to_text_moonlight.sh"]

VIDEO_RECORD_NUMBER_STILLS = 3
VIDEO_RECORD_COMMAND = [
    "rpicam-still",
    "--nopreview",
    "-t", "500",          # 500ms AE/AWB warmup (way better than --immediate)
    "--width", "1920",
    "--height", "1080",
    "--encoding", "jpg",
    "--output", "-",      # write JPEG bytes to stdout instead of disk
]

audio_model = IntentPredictor("./audio/checkpoints/encoder2_best.pt")
detector = ONNXDetector("./model_full.onnx", imgsz=640, conf_thresh=0.4)

def listen_wakeword():
    proc = subprocess.Popen(
        WAKEWORD_COMMAND,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    passed_logs = False
    for line in proc.stdout:
        print(line, end="", flush=True)
        
        if line.find("Use recording device") != -1:
            passed_logs = True
            print("DONE WITH LOGS")
            continue

        if not passed_logs:
            continue

        if line.find("keyword") != -1:
            print("DETECTED")
            break

    proc.terminate()


# returns captured video frame, audio saved to recordings/command.wav
def take_recordings():
    audio_proc = subprocess.Popen(AUDIO_RECORD_COMMAND)
    
    # Grab the frame immediately while audio is recording
    video_proc = subprocess.Popen(
        VIDEO_RECORD_COMMAND,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    # Grab frame while audio is still recording
    jpg_bytes, _ = video_proc.communicate(timeout=5)
    frame = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)

    try:
        audio_proc.wait(AUDIO_RECORD_DURATION + 2)
    except:
        audio_proc.terminate()
        print("ERROR RECORDING AUDIO")

    return frame

def parse_recordings(frame):
    proc = subprocess.Popen(
        AUDIO_STT_COMMAND + ["./recordings/command.wav"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    detections = detector.detect(frame)

    parsed = {}
    for line in proc.stdout:
        print(line, end="", flush=True)
        
        if line.find("{ \"text\":") != -1:
            parsed = json.loads(line)
            break

    return parsed.get("text", ""), detections

def call_models(frame):
    audio_text, video_bboxes = parse_recordings(frame)
    audio_prediction = audio_model.predict(audio_text)
    detected_bins = read_and_classify_labels(frame, video_bboxes, audio_model)
    
    print(audio_text, audio_prediction)
    print(detected_bins)
    
def send_to_arm():
    pass


"""
    Steps:
        1. Listen for wakeword:
            - call sherpa-onnx-keyword script
            - parse output and wait for successful keyword
            - deactivate keyword listener
        2. Take recordings:
            - save 5s audio with arecord
            - take 2-3 stills with rpicam
        3. Call models:
            - audio:
                - call sherpa-onnx (or faster-whisper) to transcribe audio (VTT)
                - pass audio transcription to bin classifier model (TCN/Encoder)
                - collect outputted bin_id
            - video:
                - pass each still into donkeysmall text identification model
                - feed outputted bounding boxes into label grouping script
                - collect bounding boxes and process with OCR for bin label names
                - feed label names back into bin classifier to determine bin_id s
            - joint:
                - match spoken bin_id with bounding box for bin
        4. Send coordinates:
            - Use ultrasonic sensor to determine arm distance to bins
            - Math out the pixel-to-world coordinates
            - Send x,y,z over serial to robotic arm
        5. arm does rest
"""

def main():
    while True:
        # listen_wakeword()
        frame = take_recordings()
        call_models(frame)
        input()

if __name__ == "__main__":
    main()
