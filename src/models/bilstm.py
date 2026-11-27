"""
src/models/bilstm.py

BiLSTM model for Arabic text classification.

Will contain:
- BiLSTMClassifier class (nn.Module)
- Embedding layer (initialized with fastText matrix)
- Bidirectional LSTM layers
- Dropout and fully connected output layer
- Forward pass returning logits
"""
import torch
import torch.nn as nn

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, num_classes: int = 7, 
                 emb_dim: int = 300, hidden_size: int = 256, 
                 num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        
        self.lstm = nn.LSTM(
            input_size=emb_dim, 
            hidden_size=hidden_size, 
            num_layers=num_layers,
            bidirectional=True, 
            batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        lengths = torch.clamp(lengths, min=1)
        
        embedded = self.embedding(ids)
        
        packed_embedded = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        packed_output, _ = self.lstm(packed_embedded)
        
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        
        batch_size, max_seq_len, hidden_dim = out.size()
        
        seq_range = torch.arange(max_seq_len, device=out.device)
        
        mask = seq_range.unsqueeze(0) < lengths.unsqueeze(1)
        
        mask_expanded = mask.unsqueeze(2).expand_as(out)
        
        out = out.masked_fill(~mask_expanded, 0.0)
        
        summed = out.sum(dim=1)
        pooled = summed / lengths.unsqueeze(1).float()
        
        pooled = self.dropout(pooled)
        logits = self.fc(pooled) 
        
        return logits