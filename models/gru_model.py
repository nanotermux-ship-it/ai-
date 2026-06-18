import torch
import torch.nn as nn


class NanoAiContextBrain(nn.Module):
    """نموذج لغوي صغير قائم على GRU، مصمم للعمل على هاتف بقدرات محدودة."""

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.GRU(
            embed_dim, hidden_dim, batch_first=True, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        embeds = self.embedding(x)
        out, hidden = self.rnn(embeds, hidden)
        logits = self.fc(out)
        return logits, hidden

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
