import csv
import random
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset

def load_rows(csv_path):
    """Read (text, label) pairs from the CSV"""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file) # maps each row's values to column names from header row
        for row in reader:
            text = row["text"].strip().lower() # Remove leading/trailing spaces around phrase and target bin label
            label = row["label"].strip()
            rows.append((text, label))
    return rows

def get_labels(rows, bin_ids_path):
    """Return sorted bin labels with 'NONE' last, writing BIN_IDS.txt if missing"""
    # Collect unique label names using a set so each bin ID appears once
    unique = set() 
    for text, label in rows:
        unique.add(label)

    # Sort all regular bin IDs alphabetically, keeping "NONE" separate for now
    labels = []
    for label in unique:
        if label != "NONE":
            labels.append(label)
    labels.sort()

    # Place "NONE" at the end if present so non-matching phrases get the final class index
    if "NONE" in unique:
        labels.append("NONE")

    # Create BIN_IDS.txt once if it does not exist yet
    out_path = Path(bin_ids_path)
    if not out_path.exists():
        # Create parent folders
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Write one label per line with a trailing newline
        out_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
    return labels

def build_vocab(train_pairs):
    """Build character-to-index mapping from training phrases only"""
    # Reserve 0 for <PAD> (matches nn.Embedding padding_idx=0) and 1 for <UNKNOWN>
    vocab = {"<PAD>": 0, "<UNKNOWN>": 1}
    
    # Walk through only training set so validation/test characters don't leak into vocab
    for text, label_idx in train_pairs:
        for ch in text:
            if ch not in vocab:
                vocab[ch] = len(vocab) # Assign next available integer index to each new character
    return vocab

def encode(text, vocab, max_len):
    """Convert a phrase into a fixed-length list of character IDs"""
    # Truncate text to max_len and map each character to its integer ID (default 1 = <UNKNOWN>)
    ids = []
    for ch in text[:max_len]:
        char_id = vocab.get(ch, 1)
        ids.append(char_id)

    # Pad shorter sequences on the right with 0 (<PAD>) so all rows have length max_len
    padding_needed = max_len - len(ids)
    for _ in range(padding_needed):
        ids.append(0)
    return ids

def make_loader(pairs, vocab, max_len, batch_size, shuffle):
    """Wrap encoded phrases and label IDs in a PyTorch DataLoader"""
    # Build separate lists of encoded input sequences and integer target labels
    encoded_texts = []
    label_ids = []
    for text, label_idx in pairs:
        encoded_texts.append(encode(text, vocab, max_len))
        label_ids.append(label_idx)

    # Convert Python lists into integer tensors
    x = torch.tensor(encoded_texts, dtype=torch.long)
    y = torch.tensor(label_ids, dtype=torch.long)

    # Pair inputs (x) and targets (y) into a dataset, then wrap in a mini-batch DataLoader
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def build_loaders(cfg):
    """Split data 80/10/10 and return train, val, and test DataLoaders plus metadata"""
    # Load rows and determine ordered list of class labels
    rows = load_rows(cfg["data"]["csv_path"])
    labels = get_labels(rows, cfg["data"]["bin_ids_path"])

    # Build lookup dictionaries converting label strings to class indices
    label_to_idx = {}
    idx_to_label = {}
    for idx, label in enumerate(labels):
        label_to_idx[label] = idx
        idx_to_label[idx] = label

    # Convert string labels to integer indices and shuffle reproducibly using cfg["seed"]
    pairs = []
    for text, label in rows:
        label_idx = label_to_idx[label]
        pairs.append((text, label_idx))
    rng = random.Random(cfg["seed"])
    rng.shuffle(pairs)

    # Slice shuffled data into 80% train, 10% validation, 10% test sets
    n = len(pairs)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)
    train_pairs = pairs[:train_end]
    val_pairs = pairs[train_end:val_end]
    test_pairs = pairs[val_end:]

    # Build character vocabulary from training data and read batch/length settings
    vocab = build_vocab(train_pairs)
    max_len = cfg["max_len"]
    batch_size = cfg["batch_size"]

    # Create DataLoaders (shuffle training batches each epoch keep val/test in order)
    train_loader = make_loader(train_pairs, vocab, max_len, batch_size, shuffle=True)
    val_loader = make_loader(val_pairs, vocab, max_len, batch_size, shuffle=False)
    test_loader = make_loader(test_pairs, vocab, max_len, batch_size, shuffle=False)

    # Package label and character mappings for training logs, eval, and inference
    meta = {"labels": labels, "label_to_idx": label_to_idx, "idx_to_label": idx_to_label, "char_to_idx": vocab}
    return train_loader, val_loader, test_loader, meta