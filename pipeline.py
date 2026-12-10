import subprocess
import json
import numpy as np
import cv2
import os
import signal
import time
import serial

from audio.src.predict import IntentPredictor
# from labelocr import read_and_classify_labels
from integration.onnxdetector import ONNXDetector
from integration.ultrasonic import get_distance
from integration.audio_preprocess import clean_and_normalize_wav
from integration.coordinateutil import pixel_to_world

from integration.bindetections import BinMapper, bins_from_detections

WAKEWORD_COMMAND = ["bash", "./integration/stream_wakeword.sh"]

AUDIO_RECORD_FILEPATH = "./recordings/command.wav"
AUDIO_RECORD_DURATION = 5 # seconds
AUDIO_RECORD_COMMAND = [
    "arecord", 
    "-r", "16000", 
    "-f", "S16_LE", 
    "-D", "plughw:3,0",
    "-d", str(AUDIO_RECORD_DURATION), 
    AUDIO_RECORD_FILEPATH,
]

AUDIO_STT_COMMAND = ["bash", "./integration/speech_to_text_moonshine.sh"]


# defaults to capturing at full OV5647 resolution 2592x1944
VIDEO_RECORD_COMMAND = [
    "rpicam-still",
    "--nopreview",
    "-t", "500",          # 500ms camera warmup
    "--encoding", "jpg",
    "--output", "-",      # write JPEG bytes to stdout instead of disk
]

ARM_SERIAL_PORT = "/dev/ttyUSB1"
ARM_SERIAL_BAUD = 115200
ARM_SERIAL_DONE = "DONE!!!"
arm_serial = serial.Serial(ARM_SERIAL_PORT, ARM_SERIAL_BAUD, timeout=10)

audio_model = IntentPredictor("./audio/checkpoints/tcn_bin_classifier.pt")
detector = ONNXDetector("./bin_data/runs/train24/weights/best.onnx", imgsz=1280, conf_thresh=0.4)
bin_mapper = BinMapper(detector.session)

def listen_wakeword():
    proc = subprocess.Popen(
        WAKEWORD_COMMAND,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    try:
        passed_logs = False
        for line in proc.stdout:
            # print(line, end="", flush=True)
            
            if line.find("Use recording device") != -1:
                passed_logs = True
                print("SAY ROBOT JUST SAY ROBOT")
                continue

            if not passed_logs:
                continue

            if line.find("keyword") != -1:
                print("DETECTED")
                break
    finally:
        # fully kill wakeword model
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        # additional time to release microphone driver
        time.sleep(0.3)


# returns captured video frame, audio saved to recordings/command.wav
def take_recordings():
    audio_proc = subprocess.Popen(AUDIO_RECORD_COMMAND)

    # move arm out of the way before taking picture of bins
    arm_serial.write(b"neutral\n")
    time.sleep(1.5)
    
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

    clean_and_normalize_wav(AUDIO_RECORD_FILEPATH, trim_sec = 0.1)

    return frame

def parse_recordings(frame):
    proc = subprocess.Popen(
        AUDIO_STT_COMMAND + [AUDIO_RECORD_FILEPATH],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    detections = detector.detect(frame)

    segments = []
    for line in proc.stdout:
        if " -- " in line and ":" in line:
            segments.append(line.split(":", 1)[1].strip())

    proc.wait()

    text = " ".join(segments)
    print(text)
    return text, detections

def call_models(frame):
    audio_text, video_bboxes = parse_recordings(frame)
    audio_prediction = audio_model.predict(audio_text)
    # detected_bins = read_and_classify_labels(frame, video_bboxes, audio_model)
    detected_bins = bins_from_detections(video_bboxes, bin_mapper)
    
    print(audio_text, audio_prediction)
    print(detected_bins)

    for dbin in detected_bins:
        if dbin["bin_id"] == audio_prediction["label"]:
            return dbin

    return None

def send_to_arm(cx, cy, distance):
    # X-axis directly forward
    # Y-axis toward side without camera
    # Z-axis directly up

    bin_world_pos = pixel_to_world(cx, cy, distance)

    print(bin_world_pos)

    x, y, z = bin_world_pos

    arm_serial.write((f"set {x} {y} {z}\n").encode())
    # log = arm_serial.read_until(ARM_SERIAL_DONE.encode())
    # print(log.decode("UTF-8"))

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
                - regex magic to determine bin_id from label directly (speech trained model wasn't very accurate with label text)
            - joint:
                - match spoken bin_id with bounding box for bin
        4. Send coordinates:
            - Use ultrasonic sensor to determine arm distance to bins
            - Math out the pixel-to-world coordinates
            - Send x,y,z over serial to robotic arm
        5. arm does rest
"""

def main():
    try:
        
        while True:
            listen_wakeword()
            frame = take_recordings()
            dbin = call_models(frame)
            distance = get_distance()
            if dbin == None:
                print("NO MATCHING BIN FOUND")
                continue
            
            print(dbin)

            cx, cy = dbin["center_px"]
            send_to_arm(cx, cy, distance)
        
        # input()
    finally:
        arm_serial.close()

if __name__ == "__main__":
    main()
