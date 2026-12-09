# cd /home/pi/sherpa-onnx-precompiled
SHERPA_DIR=/home/pi/sherpa-onnx-precompiled

$SHERPA_DIR/bin/sherpa-onnx-offline \
  --print-args=false \
  --moonshine-encoder=$SHERPA_DIR/sherpa-onnx-moonshine-base-en-quantized-2026-02-27/encoder_model.ort \
  --moonshine-merged-decoder=$SHERPA_DIR/sherpa-onnx-moonshine-base-en-quantized-2026-02-27/decoder_model_merged.ort \
  --tokens=$SHERPA_DIR/sherpa-onnx-moonshine-base-en-quantized-2026-02-27/tokens.txt \
  $1
