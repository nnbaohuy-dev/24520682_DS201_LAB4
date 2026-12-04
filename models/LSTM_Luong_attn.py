import torch
import torch.nn as nn
from typing import Tuple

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
            input_size = d_model, 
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

        self.attn_combine = nn.Linear(
            in_features=2*d_model,
            out_features=d_model,
            bias=False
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

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.train()
        embedded_x = self.src_embedding(x)
        bs, l, dim = embedded_x.shape
        src_mask = (x != self.vocab.pad_idx)
        
        hidden_states = []
        hidden_state = torch.zeros((self.n_encoder, bs, dim)).to(x.device)
        cell_state = torch.zeros((self.n_encoder, bs, dim)).to(x.device)
        for ith in range(l):
            _, (hidden_state, cell_state) = self.encoder(embedded_x[:, ith].unsqueeze(1), (hidden_state, cell_state))
            hidden_states.append(hidden_state.unsqueeze(2))

        enc_hidden_states: torch.Tensor = torch.cat(hidden_states, dim=2)
        enc_hidden_states = enc_hidden_states[-1]
        _, tgt_len = y.shape
        dec_hidden_state = torch.zeros((self.n_decoder, bs, dim)).to(x.device)
        dec_cell_state = torch.zeros((self.n_decoder, bs, dim)).to(x.device)
        logits = []
        for ith in range(tgt_len - 1):
            y_ith = y[:, ith].unsqueeze(-1)
            attn_hidden, dec_hidden_state, dec_cell_state = self.forward_step(
                y_ith, enc_hidden_states, src_mask, dec_hidden_state, dec_cell_state
            )
            logit = self.output_head(attn_hidden)
            logits.append(logit.unsqueeze(1))
        
        logits = torch.cat(logits, dim=1)
        
        loss = self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), y[:, 1:].reshape(-1, ))

        return loss
    
    def aligning(self, query: torch.Tensor, k_v: torch.Tensor, src_mask: torch.Tensor):
        a = torch.bmm(k_v, query.unsqueeze(-1)).squeeze(-1)
        a = a.masked_fill(~src_mask, float("-inf"))
        a = nn.functional.softmax(a, dim=-1)
        context = torch.bmm(a.unsqueeze(1), k_v).squeeze(1)

        return context
    
    def forward_step(
            self, 
            input_ids: torch.Tensor, 
            enc_hidden_states: torch.Tensor,
            src_mask: torch.Tensor,
            dec_hidden_state: torch.Tensor,
            dec_cell_state: torch.Tensor
        ):

        embedded_input = self.tgt_embedding(input_ids)
        _, (dec_hidden_state, dec_cell_state) = self.decoder(embedded_input, (dec_hidden_state, dec_cell_state))

        query = dec_hidden_state[-1] 
        context = self.aligning(query, enc_hidden_states, src_mask) 
        attn_hidden = torch.tanh(self.attn_combine(torch.cat([context, query], dim=-1)))

        return attn_hidden, dec_hidden_state.contiguous(), dec_cell_state.contiguous()

    def predict(self, x: torch.Tensor):
        self.eval()
        embedded_x = self.src_embedding(x)
        bs, l, dim = embedded_x.shape
        src_mask = (x != self.vocab.pad_idx)
        
        hidden_states = []
        hidden_state = torch.zeros((self.n_encoder, bs, dim)).to(x.device)
        cell_state = torch.zeros((self.n_encoder, bs, dim)).to(x.device)
        for ith in range(l):
            _, (hidden_state, cell_state) = self.encoder(embedded_x[:, ith].unsqueeze(1), (hidden_state, cell_state))
            hidden_states.append(hidden_state.unsqueeze(2))

        enc_hidden_states: torch.Tensor = torch.cat(hidden_states, dim=2)
        enc_hidden_states = enc_hidden_states[-1]
        dec_hidden_state = torch.zeros((self.n_decoder, bs, dim)).to(x.device)
        dec_cell_state = torch.zeros((self.n_decoder, bs, dim)).to(x.device)
        y_ith = torch.zeros(bs, 1).fill_(self.vocab.bos_idx).long().to(x.device)
        mark_eos = torch.zeros_like(y_ith).bool()
        outputs = []
        while True:
            attn_hidden, dec_hidden_state, dec_cell_state = self.forward_step(
                y_ith, enc_hidden_states, src_mask, dec_hidden_state, dec_cell_state
            )
            logit = self.output_head(attn_hidden)
            
            y_ith = logit.argmax(dim=-1, keepdim=True).long()
            is_eos = (y_ith == self.vocab.eos_idx)

            outputs.append(y_ith.masked_fill(mark_eos | is_eos, self.vocab.pad_idx))
            mark_eos = mark_eos | is_eos

            if mark_eos.all():
                break

        outputs = torch.cat(outputs, dim=-1)
        
        return outputs