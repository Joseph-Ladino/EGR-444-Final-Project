import torch
import argparse
from model import build_model
from dataset import encode

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=False, default="tcn_bin_classifier.pt")
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.model, map_location=torch.device("cpu"))
    vocab = checkpoint['char_to_idx']
    max_len = checkpoint['cfg']['max_len']
    idx_to_label = checkpoint['idx_to_label']

    encoded_input = encode(args.input, vocab, max_len)

    model = build_model(len(vocab), len(idx_to_label), checkpoint['cfg']).to("cpu")
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    with torch.inference_mode():
        output = model(torch.tensor([encoded_input]))
        pred_class_idx = output[0].argmax().item()
        print(idx_to_label[pred_class_idx])

if __name__ == "__main__":
    main()
