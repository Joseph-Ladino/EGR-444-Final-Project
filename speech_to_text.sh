# cd /home/pi/sherpa-onnx-precompiled
SHERPA_DIR=/home/pi/sherpa-onnx-precompiled

exec $SHERPA_DIR/bin/sherpa-onnx \
  --print-args=false \
  --encoder=$SHERPA_DIR/sherpa-onnx-streaming-zipformer-en-2023-06-26/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx \
  --decoder=$SHERPA_DIR/sherpa-onnx-streaming-zipformer-en-2023-06-26/decoder-epoch-99-avg-1-chunk-16-left-128.onnx \
  --joiner=$SHERPA_DIR/sherpa-onnx-streaming-zipformer-en-2023-06-26/joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx \
  --tokens=$SHERPA_DIR/sherpa-onnx-streaming-zipformer-en-2023-06-26/tokens.txt \
  $1
