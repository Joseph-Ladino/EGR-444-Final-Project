cd /home/pi/sherpa-onnx-precompiled

sherpa-onnx-cli text2token \
  --tokens sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/tokens.txt \
  --tokens-type bpe \
  --bpe-model sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/bpe.model \
  keywords_raw.txt keywords.txt
