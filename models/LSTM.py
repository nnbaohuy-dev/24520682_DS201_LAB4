import torch
import torch.nn as nn

from data_utils.vocab import Vocab

class Seq2seqLSTM(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 n_encoder: int, 
                 n_decoder: int,
                 dropout: float, 
                 vocab: Vocab
    ):
        super().__init__()

        self.vocab = vocab
        self.n_encoder = n_encoder
        self.n_decoder = n_decoder

        self.src_embedding = nn.Embedding(
            num_embeddings=vocab.total_src_tokens, 
            embedding_dim=d_model, 
            padding_idx=vocab.pad_idx
        )
        
        self.encoder = nn.LSTM(
            input_size=d_model, 
            hidden_size=d_model, 
            num_layers=n_encoder, 
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens, 
            embedding_dim=d_model, 
            padding_idx=vocab.pad_idx
        )

        self.decoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_decoder, 
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )
        
        self.output_head = nn.Linear(
            in_features=d_model,
            out_features=vocab.total_tgt_tokens
        )
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        embedded_x = self.src_embedding(x)
        bs, l, dim = embedded_x.shape

        hidden_state = torch.zeros((self.n_encoder, bs, dim)).to(x.device) 
        cell_state = torch.zeros((self.n_encoder, bs, dim)).to(x.device)  
        for ith in range(l):
            _, (new_hidden_state, new_cell_state) = self.encoder(
                embedded_x[:, ith].unsqueeze(1), (hidden_state, cell_state)
            )
            mask = (x[:, ith] != self.vocab.pad_idx).reshape(1, bs, 1)
            hidden_state = torch.where(mask, new_hidden_state, hidden_state)
            cell_state = torch.where(mask, new_cell_state, cell_state)

        dec_hidden_state = hidden_state[:self.n_decoder]
        dec_cell_state = cell_state[:self.n_decoder]
        _, tgt_len = y.shape
        logits = []
        for ith in range(tgt_len - 1):
            y_ith = y[:, ith].unsqueeze(-1)
            dec_hidden_state, dec_cell_state = self.forward_step(y_ith, dec_hidden_state, dec_cell_state)
            last_hidden_states = dec_hidden_state[-1]
            logit = self.output_head(last_hidden_states)
            logits.append(logit.unsqueeze(1))
        
        logits = torch.cat(logits, dim=1)
        
        loss = self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), y[:, 1:].reshape(-1, ))

        return loss
    
    def forward_step(
            self, 
            input_ids: torch.Tensor, 
            dec_hidden_state: torch.Tensor,
            dec_cell_state: torch.Tensor
        ):

        embedded_input = self.tgt_embedding(input_ids)
        _, (dec_hidden_state, dec_cell_state) = self.decoder(embedded_input, (dec_hidden_state, dec_cell_state))

        return dec_hidden_state.contiguous(), dec_cell_state.contiguous()

    def predict(self, x: torch.Tensor):
        self.eval()
        embedded_x = self.src_embedding(x)
        bs, l, dim = embedded_x.shape
        
        hidden_state = torch.zeros((self.n_encoder, bs, dim)).to(x.device)
        cell_state = torch.zeros((self.n_encoder, bs, dim)).to(x.device)
        for ith in range(l):
            _, (new_hidden_state, new_cell_state) = self.encoder(
                embedded_x[:, ith].unsqueeze(1), (hidden_state, cell_state)
            )
            mask = (x[:, ith] != self.vocab.pad_idx).reshape(1, bs, 1)
            hidden_state = torch.where(mask, new_hidden_state, hidden_state)
            cell_state = torch.where(mask, new_cell_state, cell_state)

        dec_hidden_state = hidden_state[:self.n_decoder]
        dec_cell_state = cell_state[:self.n_decoder]
        y_ith = torch.zeros(bs, 1).fill_(self.vocab.bos_idx).long().to(x.device)
        mark_eos = torch.zeros(bs, ).bool().to(x.device)
        outputs = []
        while True:
            dec_hidden_state, dec_cell_state = self.forward_step(y_ith, dec_hidden_state, dec_cell_state)
            last_hidden_states = dec_hidden_state[-1] 
            logit = self.output_head(last_hidden_states)
            
            y_ith = logit.argmax(dim=-1, keepdim=True).long()
            is_eos = (y_ith.squeeze(-1) == self.vocab.eos_idx)

            outputs.append(y_ith.masked_fill((mark_eos | is_eos).unsqueeze(-1), self.vocab.pad_idx))
            mark_eos = mark_eos | is_eos

            if all(mark_eos.tolist()):
                break

        outputs = torch.cat(outputs, dim=-1)
        
        return outputs