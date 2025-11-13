
import torch
import torch.nn as nn

class SEDTransformer(nn.Module):
    def __init__(self, num_emotions=8, d_model=128, nhead=4, num_layers=4):
        super().__init__()
        self.frame = nn.Linear(16000, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_emotions)

    def forward(self, x):
        x = self.frame(x)
        x = self.transformer(x)
        x = self.classifier(x)
        return x
