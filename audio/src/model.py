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

def build_model(vocab_size, num_classes, cfg):
    return SimpleTCN(vocab_size=vocab_size, num_classes=num_classes, embed_dim=cfg["embed_dim"], channels=cfg["channels"], 
                     dilations=cfg["dilations"], dropout=cfg["dropout"])