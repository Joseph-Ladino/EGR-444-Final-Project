import subprocess
import json
from multiprocessing import Process
from audio.src.predict import IntentPredictor

WAKEWORD_COMMAND = ["bash", "./stream_wakeword.sh"]

AUDIO_RECORD_DURATION = 5 # seconds
AUDIO_RECORD_COMMAND = ["arecord", "-r", "16000", "-f", "S16_LE", "-d", str(AUDIO_RECORD_DURATION), "./recordings/command.wav"]

AUDIO_STT_COMMAND = ["bash", "./speech_to_text.sh"]

VIDEO_RECORD_NUMBER_STILLS = 3
VIDEO_RECORD_COMMAND = ["rpicam-still", "--immediate", "--encoding", "png", "--output", "bins.png"] # filename will be updated in video_record

audio_model = IntentPredictor("./audio/checkpoints/encoder2_best.pt")

# https://stackoverflow.com/a/7207336
def runInParallel(*fns):
    proc = []
    for fn in fns:
        p = Process(target=fn)
        p.start()
        proc.append(p)
        
    for p in proc:
        p.join()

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

        if line.find("keyword"):
            print("DETECTED")
            break

    proc.terminate()


def audio_record():
    proc = subprocess.Popen(
        AUDIO_RECORD_COMMAND
    )

    try:
        proc.wait(AUDIO_RECORD_DURATION + 2)
    except:
        proc.terminate()
        print("ERROR RECORDING AUDIO")

def video_record():
    for i in range(VIDEO_RECORD_NUMBER_STILLS):
        VIDEO_RECORD_COMMAND[-1] = f"./recordings/bins_{i}.png"
        proc = subprocess.Popen(
            VIDEO_RECORD_COMMAND
        )

        try:
            proc.wait(4) # kinda arbitrary wait time
        except:
            proc.terminate()
            print("ERROR RECORDING VIDEO STILLS")

def take_recordings():
    runInParallel(audio_record, video_record)

def get_audio_text():
    proc = subprocess.Popen(
        AUDIO_STT_COMMAND,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    parsed = {}

    for line in proc.stdout:
        print(line, end="", flush=True)
        
        if line.find("{ \"text\":") != -1:
            parsed = json.loads(line)
            break

    return parsed.get("text", "")

def call_models():
    text = get_audio_text()
    prediction = audio_model.predict(text)
    print(text, prediction)
    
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
        # take_recordings()
        call_models()
        input()

if __name__ == "__main__":
    main()
