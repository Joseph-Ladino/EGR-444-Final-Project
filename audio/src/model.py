import math
import torch
import torch.nn as nn

class ResBlock(nn.Module):
    """Residual 1D convolution block with dilation, normalization, and dropout"""
    def __init__(self, ch, dilation, dropout):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(ch, ch, kernel_size=3, padding="same", dilation=dilation), nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(dropout))
    def forward(self, x):
        return x + self.block(x)

class SimpleTCN(nn.Module):
    """Character-level 1D Temporal Convolutional Network for intent classification"""
    def __init__(self, vocab_size, num_classes, embed_dim, channels, dilations, dropout):
        super().__init__()
        # Index 0 is <PAD>, so keep its embedding vector pinned to zeros
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # Project character embeddings to the TCN channel width
        self.proj = nn.Conv1d(embed_dim, channels, kernel_size=1)

        blocks = []
        for dilation in dilations:
            blocks.append(ResBlock(channels, dilation, dropout))
        self.blocks = nn.ModuleList(blocks)

        # Combine max + mean pooled features (channels * 2) to get a score for each bin
        self.fc = nn.Sequential(nn.Linear(channels * 2, channels), nn.GELU(), nn.Linear(channels, num_classes))

    def forward(self, x):
        h = self.emb(x) # x shape: (batch, seq_len) -> emb shape (batch, seq_len, embed_dim)
        h = h.transpose(1, 2) # Conv1d expects (batch, channels, seq_len) so swap sequence and embedding axes
        h = self.proj(h)

        # Pass sequence representations through each dilated residual block 
        for block in self.blocks:
            h = block(h)

        # Pool across time using both peak & avg activation 
        max_pool = h.max(dim=-1).values
        mean_pool = h.mean(dim=-1)
        pooled = torch.cat([max_pool, mean_pool], dim=-1)
        values = self.fc(pooled)
        return values

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 256):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)  
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1), :])

class SimpleCharEncoder(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dim_feedforward: int = 128,
                 dropout: float = 0.1, max_len: int = 256, pad_idx: int = 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout, max_len=max_len)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.fc = nn.Linear(d_model * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_mask = x == self.pad_idx  # True at <PAD> positions
        h = self.pos_enc(self.embedding(x) * math.sqrt(self.d_model))
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).unsqueeze(-1).float()  # mask out <PAD> tokens before mean pool
        mean_pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        max_pooled = h.masked_fill(pad_mask.unsqueeze(-1), -1e9).max(dim=1).values
        pooled = torch.cat([mean_pooled, max_pooled], dim=-1)
        return self.fc(pooled)

def build_model(vocab_size: int, num_classes: int, cfg: dict) -> nn.Module:
    model_type = cfg["model"]["type"].lower()
    if model_type == "tcn":
        return SimpleTCN(vocab_size=vocab_size, num_classes=num_classes, embed_dim=cfg["embed_dim"], channels=cfg["channels"], 
                         dilations=cfg["dilations"], dropout=cfg["dropout"])
    if model_type == "encoder":
        return SimpleCharEncoder(vocab_size=vocab_size, num_classes=num_classes, d_model=cfg.get("d_model", 64), nhead=cfg.get("nhead", 4),
                                 num_layers=cfg.get("num_layers", 2), dim_feedforward=cfg.get("dim_feedforward", 128), dropout=cfg.get("dropout", 0.1),
                                 max_len=cfg.get("max_len", 256), pad_idx=cfg.get("pad_idx", 0))
    raise ValueError(f"Unknown model type: {model_type}")