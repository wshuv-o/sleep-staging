import torch
import torch.nn as nn
from staging_cnn import StagingCNN


class StagingSeqNet(nn.Module):
    def __init__(self, in_ch=4, n_classes=5, hidden=128, lstm_layers=2, dropout=0.5):
        super().__init__()
        enc = StagingCNN(in_ch=in_ch, n_classes=n_classes, dropout=dropout)
        self.features = enc.features
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.feat_dim = 128
        self.lstm = nn.LSTM(self.feat_dim, hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        B, L, C, T = x.shape
        x = x.reshape(B * L, C, T)
        f = self.pool(self.features(x)).flatten(1)
        f = f.reshape(B, L, self.feat_dim)
        h, _ = self.lstm(f)
        return self.head(h)


if __name__ == "__main__":
    m = StagingSeqNet(in_ch=4)
    x = torch.randn(2, 20, 4, 3000)
    out = m(x)
    print("out:", out.shape, "| params:",
          f"{sum(p.numel() for p in m.parameters()):,}")
