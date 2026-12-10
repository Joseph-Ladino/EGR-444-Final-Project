# Integration Files
This directory contains several python modules and bash helper scripts to flush out the whole pipeline.

| File                          | Description                                                                                     |
| :---------------------------- | :---------------------------------------------------------------------------------------------- |
| `audio_preprocess.py`         | Code to trim, filter, and normalize gain on 16bit audio wav files                               |
| `coordinate_util.py`          | Performs pixel-to-world transforms for mounted camera                                           |
| `labelocr.py`                 | Constructs bin IDs and bounding boxes from raw word detections/boxes                            |
| `onnxdetector.py`             | Wrapper class around onnxruntime that loads, scales, & pads raw input before running YOLO model |
| `ultrasonic.py`               | Driver for ultrasonic distance sensor                                                           |
| `speech_to_text_moonshine.sh` | Bash script to run Silero-VAD/Moonshine speech-to-text models through sherpa-onnx               |
| `stream_wakeword.sh`          | Bash script to run Zipformer Gigaspeak-3.3M keyword spotter through sherpa-onnx                 |
| `update_keywords.sh`          | Bash script to generate keywords.txt file from keywords_raw.txt for wakeword script             |

Note: sherpa-onnx binaries and models are not included in this repository and are assumed to be installed in a different directory. Update `$SHERPA_DIR` in each bash script to the root of the extracted release from their GitHub.