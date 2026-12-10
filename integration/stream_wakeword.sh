SHERPA_DIR=/home/pi/sherpa-onnx-precompiled

exec $SHERPA_DIR/bin/sherpa-onnx-keyword-spotter-alsa \
  --encoder=$SHERPA_DIR/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/encoder-epoch-12-avg-2-chunk-16-left-64.onnx \
  --decoder=$SHERPA_DIR/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/decoder-epoch-12-avg-2-chunk-16-left-64.onnx \
  --joiner=$SHERPA_DIR/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/joiner-epoch-12-avg-2-chunk-16-left-64.onnx \
  --tokens=$SHERPA_DIR/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/tokens.txt \
  --keywords-file=$SHERPA_DIR/keywords.txt \
  plughw:3,0
