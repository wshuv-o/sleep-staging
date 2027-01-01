import torch
import torch.nn as nn


def _bn_relu(c):
    return nn.Sequential(nn.BatchNorm1d(c), nn.ReLU(inplace=True))


class DualResCNN(nn.Module):
    def __init__(self, in_ch=4, fs=100, dropout=0.5, feat_pool=4):
        super().__init__()
        self.small = nn.Sequential(
            nn.Conv1d(in_ch, 64, fs // 2, stride=fs // 16 or 1, padding=fs // 4, bias=False),
            _bn_relu(64), nn.MaxPool1d(8, 8), nn.Dropout(dropout),
            nn.Conv1d(64, 128, 8, padding=4, bias=False), _bn_relu(128),
            nn.Conv1d(128, 128, 8, padding=4, bias=False), _bn_relu(128),
            nn.Conv1d(128, 128, 8, padding=4, bias=False), _bn_relu(128),
            nn.MaxPool1d(4, 4),
        )
        self.large = nn.Sequential(
            nn.Conv1d(in_ch, 64, fs * 4, stride=fs // 2 or 1, padding=fs * 2, bias=False),
            _bn_relu(64), nn.MaxPool1d(4, 4), nn.Dropout(dropout),
            nn.Conv1d(64, 128, 6, padding=3, bias=False), _bn_relu(128),
            nn.Conv1d(128, 128, 6, padding=3, bias=False), _bn_relu(128),
            nn.Conv1d(128, 128, 6, padding=3, bias=False), _bn_relu(128),
            nn.MaxPool1d(2, 2),
        )
        self.gp = nn.AdaptiveAvgPool1d(feat_pool)
        self.feat_dim = 128 * feat_pool * 2

    def forward(self, x):
        s = self.gp(self.small(x)).flatten(1)
        l = self.gp(self.large(x)).flatten(1)
        return torch.cat([s, l], dim=1)


class DeepSleepSeq(nn.Module):
    def __init__(self, in_ch=4, n_classes=5, hidden=256, lstm_layers=2, dropout=0.5):
        super().__init__()
        self.encoder = DualResCNN(in_ch=in_ch, dropout=dropout)
        fd = self.encoder.feat_dim
        self.proj = nn.Sequential(nn.Linear(fd, 256), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.lstm = nn.LSTM(256, hidden, num_layers=lstm_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.res = nn.Linear(256, 2 * hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))
        self.epoch_head = nn.Linear(256, n_classes)

    def encode(self, x):
        return self.proj(self.encoder(x))

    def classify_epoch(self, x):
        return self.epoch_head(self.encode(x))

    def forward(self, x):
        B, L, C, T = x.shape
        f = self.encode(x.reshape(B * L, C, T)).reshape(B, L, -1)
        h, _ = self.lstm(f)
        return self.head(h + self.res(f))


if __name__ == "__main__":
    m = DeepSleepSeq(in_ch=4)
    x = torch.randn(2, 20, 4, 3000)
    print("seq out:", m(x).shape)
    print("epoch out:", m.classify_epoch(torch.randn(8, 4, 3000)).shape)
    print("params:", f"{sum(p.numel() for p in m.parameters()):,}",
          "| encoder feat_dim:", m.encoder.feat_dim)
