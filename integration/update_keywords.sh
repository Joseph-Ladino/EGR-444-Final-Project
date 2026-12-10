SHERPA_DIR=/home/pi/sherpa-onnx-precompiled

sherpa-onnx-cli text2token \
  --tokens $SHERPA_DIR/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/tokens.txt \
  --tokens-type bpe \
  --bpe-model $SHERPA_DIR/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/bpe.model \
  $SHERPA_DIR/keywords_raw.txt $SHERPA_DIR/keywords.txt
