import torch
import torch.nn as nn
import torchvision.models as models


class RadiologyEncoder(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        base = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(1024, embed_dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        conv_feat = self.features(x)                
        pooled = self.pool(conv_feat).view(x.size(0), -1)
        img_emb = self.proj(self.relu(pooled))       
        return img_emb, conv_feat


class GRUDecoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_dim: int, num_layers: int, pad_idx: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(
            input_size=embed_dim + embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, img_emb, input_ids):
        tok_emb = self.embedding(input_ids)          
        img_rep = img_emb.unsqueeze(1).expand(-1, tok_emb.size(1), -1) 
        dec_in = torch.cat([tok_emb, img_rep], dim=-1)                  
        out, _ = self.gru(dec_in)
        logits = self.fc_out(out)                    
        return logits


class MultiTaskModel(nn.Module):

    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_dim: int, num_layers: int,
                 pad_idx: int, num_labels: int):
        super().__init__()
        self.encoder = RadiologyEncoder(embed_dim)
        self.decoder = GRUDecoder(vocab_size, embed_dim, hidden_dim, num_layers, pad_idx)
        self.cls_head = nn.Linear(embed_dim, num_labels)

    def forward(self, images, input_ids):
        img_emb, conv_feat = self.encoder(images)
        seq_logits = self.decoder(img_emb, input_ids)   
        cls_logits = self.cls_head(img_emb)            
        return seq_logits, cls_logits, conv_feat

    def generate(self, images, bos_idx: int, eos_idx: int,
                 max_len: int = 96, device: str = "cpu"):

        self.eval()
        with torch.no_grad():
            images = images.to(device)
            img_emb, _ = self.encoder(images)
            B = images.size(0)

            input_ids = torch.full((B, 1), bos_idx,
                                   dtype=torch.long, device=device)
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            outputs = []

            for _ in range(max_len):
                tok_emb = self.decoder.embedding(input_ids)
                img_rep = img_emb.unsqueeze(1).expand(-1, tok_emb.size(1), -1)
                dec_in = torch.cat([tok_emb, img_rep], dim=-1)
                dec_out, _ = self.decoder.gru(dec_in)
                step_logits = self.decoder.fc_out(dec_out[:, -1, :])  # [B,V]
                next_tokens = step_logits.argmax(-1)                  # [B]
                outputs.append(next_tokens.unsqueeze(1))
                input_ids = torch.cat([input_ids, next_tokens.unsqueeze(1)], dim=1)
                finished |= (next_tokens == eos_idx)
                if finished.all():
                    break

            outputs = torch.cat(outputs, dim=1)  # [B,T]
        return outputs
