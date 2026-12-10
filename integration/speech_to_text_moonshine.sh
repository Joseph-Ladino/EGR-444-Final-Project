SHERPA_DIR=/home/pi/sherpa-onnx-precompiled

$SHERPA_DIR/bin/sherpa-onnx-vad-with-offline-asr \
  --print-args=false \
  --silero-vad-model=$SHERPA_DIR/silero_vad.onnx \
  --silero-vad-threshold=0.4 \
  --moonshine-encoder=$SHERPA_DIR/sherpa-onnx-moonshine-base-en-quantized-2026-02-27/encoder_model.ort \
  --moonshine-merged-decoder=$SHERPA_DIR/sherpa-onnx-moonshine-base-en-quantized-2026-02-27/decoder_model_merged.ort \
  --tokens=$SHERPA_DIR/sherpa-onnx-moonshine-base-en-quantized-2026-02-27/tokens.txt \
  "$1" 2>/dev/null
    