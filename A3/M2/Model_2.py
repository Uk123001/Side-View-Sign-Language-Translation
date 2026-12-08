"""
Model 2 - ST-GCN + PYRAMIDAL LSTM + attention model for sign language translation.

Tests the TEMPORAL encoder:
    "Does reducing temporal resolution (pyramidal pooling) improve long-sequence
     modeling and reduce memory decay?"

Reference: Chan, Jaitly, Le, Vinyals, "Listen, Attend and Spell", ICASSP 2016.

Everything is IDENTICAL to the base model (lstm.py v7) except the LSTM encoder:
    - node layout (N = 195, C = 3), adjacency, ST-GCN blocks (3 x 64 ch, kernel 9)
    - flatten into LSTM: (B, T, 195 * 64 = 12,480)
    - bridge (2 linear layers, 192 -> 192), decoder, Luong "general" attention,
      output layer (384 -> vocab), dropout values, generation strategy

Changed (per the Assignment_3_Models.docx, Model 2 column):
    - 3-layer pyramidal LSTM encoder
        layer 1 : LSTM(12,480 -> 192)                        length T
        merge   : concat adjacent timesteps (192 -> 384)     length ceil(T/2)
        layer 2 : LSTM(384 -> 192) + residual skip           length ceil(T/2)
        merge   : concat adjacent timesteps (192 -> 384)     length ceil(T/4)
        layer 3 : LSTM(384 -> 192) + residual skip           length ceil(T/4)
      Residual skip (layers 2 and 3) = parameter-free average of the merged pair,
      added to the layer output.
    - Lengths become ceil(len / 2) after each merge and the source mask is
      updated, so attention runs over the shortened memory.
    - (h, c) for the decoder bridge come from the LAST pyramid layer; the bridge
      linear layers are the same as in the base model.

Approx. extra parameters vs. base: layers 2 and 3 are ~0.44M each (~ +0.89M).

Node layout - N = 195:
    33  pose landmarks
    21  left hand
    21  right hand
    120 face landmarks (every 4th of the original 478)
C = 3 (x, y, z)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# Node layout (unchanged)
# =============================================================================
N_POSE = 33
N_HAND = 21
N_FACE_FULL = 478
FACE_STRIDE = 4
FACE_INDICES = list(range(0, N_FACE_FULL, FACE_STRIDE))  # 120 points
N_FACE = len(FACE_INDICES)

TOTAL_N = N_POSE + N_HAND + N_HAND + N_FACE  # 195

POSE_START = 0
LHAND_START = N_POSE
RHAND_START = N_POSE + N_HAND
FACE_START = N_POSE + 2 * N_HAND

POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16


def build_pose_edges():
    return [
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
        (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
        (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
        (27, 29), (27, 31), (29, 31), (28, 30), (28, 32), (30, 32),
    ]


def build_hand_edges():
    return [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]


def build_face_edges():
    edges = []
    for i in range(N_FACE - 1):
        edges.append((i, i + 1))
        if i + 2 < N_FACE:
            edges.append((i, i + 2))
    return edges


def build_adjacency():
    A = np.zeros((TOTAL_N, TOTAL_N), dtype=np.float32)

    for i, j in build_pose_edges():
        A[POSE_START + i, POSE_START + j] = 1
        A[POSE_START + j, POSE_START + i] = 1

    for i, j in build_hand_edges():
        A[LHAND_START + i, LHAND_START + j] = 1
        A[LHAND_START + j, LHAND_START + i] = 1
        A[RHAND_START + i, RHAND_START + j] = 1
        A[RHAND_START + j, RHAND_START + i] = 1

    for i, j in build_face_edges():
        A[FACE_START + i, FACE_START + j] = 1
        A[FACE_START + j, FACE_START + i] = 1

    A[POSE_START + POSE_LEFT_WRIST, LHAND_START + 0] = 1
    A[LHAND_START + 0, POSE_START + POSE_LEFT_WRIST] = 1
    A[POSE_START + POSE_RIGHT_WRIST, RHAND_START + 0] = 1
    A[RHAND_START + 0, POSE_START + POSE_RIGHT_WRIST] = 1

    A = A + np.eye(TOTAL_N, dtype=np.float32)
    return A


def normalize_adjacency(A):
    D = A.sum(axis=1)
    D_inv_sqrt = np.power(D, -0.5, where=D > 0)
    D_inv_sqrt[D == 0] = 0
    D_mat = np.diag(D_inv_sqrt)
    return D_mat @ A @ D_mat


# =============================================================================
# ST-GCN block (unchanged)
# =============================================================================
class STGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, A_norm, temporal_kernel=9, dropout=0.25):
        super().__init__()
        self.register_buffer("A", torch.from_numpy(A_norm).float())
        self.gcn_weight = nn.Linear(in_channels, out_channels)
        pad = (temporal_kernel - 1) // 2
        self.tcn = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=(temporal_kernel, 1),
            padding=(pad, 0),
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Identity() if in_channels == out_channels
            else nn.Linear(in_channels, out_channels)
        )

    def forward(self, x):
        res = self.residual(x)
        x = self.gcn_weight(x)
        x = torch.einsum("btnc,nm->btmc", x, self.A)
        x = x.permute(0, 3, 1, 2)
        x = self.tcn(x)
        x = self.bn(x)
        x = x.permute(0, 2, 3, 1)
        x = self.dropout(self.relu(x + res))
        return x


# =============================================================================
# MODEL 2: ST-GCN + 3-layer PYRAMIDAL LSTM encoder
# =============================================================================
def lengths_to_mask(lengths, max_len):
    """(B,) int lengths -> (B, max_len) bool mask (True = valid frame)."""
    steps = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return steps < lengths.unsqueeze(1)


def pyramid_merge(x, lengths):
    """
    Halve the temporal length by concatenating adjacent timesteps.

    x:       (B, T, D)  - padded positions must be zero
    lengths: (B,)       - true lengths (long tensor, on x.device)

    returns:
        merged:      (B, ceil(T/2), 2D)  concatenated pair  [x_{2t} ; x_{2t+1}]
        pair_avg:    (B, ceil(T/2), D)   parameter-free average of the pair
                                         (only over VALID frames, so a lone
                                         trailing frame is not halved)
        new_lengths: (B,)                ceil(lengths / 2)
    """
    B, T, D = x.shape
    if T % 2 == 1:                                   # pad one zero frame
        x = torch.cat([x, x.new_zeros(B, 1, D)], dim=1)
        T += 1

    pairs = x.reshape(B, T // 2, 2, D)               # (B, T/2, 2, D)
    merged = pairs.reshape(B, T // 2, 2 * D)         # concat adjacent steps

    valid = lengths_to_mask(lengths, T).reshape(B, T // 2, 2).float()
    n_valid = valid.sum(dim=2, keepdim=True).clamp(min=1.0)       # (B, T/2, 1)
    pair_avg = pairs.sum(dim=2) / n_valid                          # (B, T/2, D)

    new_lengths = (lengths + 1) // 2                  # ceil(len / 2)
    return merged, pair_avg, new_lengths


class PyramidalLSTMEncoder(nn.Module):
    """
    3-layer pyramidal LSTM.
        layer 1: input gcn_channels*num_nodes (12,480), hidden 192
        layers 2, 3: input 2*hidden (384), hidden 192, residual skip from the
                     parameter-free pair average
    """

    def __init__(self, input_size, hidden=192, dropout=0.25):
        super().__init__()
        self.hidden = hidden
        self.lstm1 = nn.LSTM(input_size, hidden, num_layers=1, batch_first=True)
        self.lstm2 = nn.LSTM(2 * hidden, hidden, num_layers=1, batch_first=True)
        self.lstm3 = nn.LSTM(2 * hidden, hidden, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _run(lstm, x, lengths):
        """Packed LSTM pass that returns zero-padded outputs of the same T."""
        T = x.size(1)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h_n, c_n) = lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=T)
        return out, (h_n, c_n)

    def forward(self, x, lengths):
        # ---- layer 1 (full temporal resolution) ----
        out1, _ = self._run(self.lstm1, x, lengths)

        # ---- merge -> layer 2 (T/2) ----
        m2, avg2, len2 = pyramid_merge(out1, lengths)
        out2, _ = self._run(self.lstm2, self.dropout(m2), len2)
        out2 = out2 + avg2                              # residual skip (layer 2)
        # keep padded positions exactly zero after the residual add
        out2 = out2 * lengths_to_mask(len2, out2.size(1)).unsqueeze(-1)

        # ---- merge -> layer 3 (T/4) ----
        m3, avg3, len3 = pyramid_merge(out2, len2)
        out3, (h_n, c_n) = self._run(self.lstm3, self.dropout(m3), len3)
        out3 = out3 + avg3                              # residual skip (layer 3)
        out3 = out3 * lengths_to_mask(len3, out3.size(1)).unsqueeze(-1)

        mask3 = lengths_to_mask(len3, out3.size(1))
        return out3, (h_n, c_n), mask3


class STGCNPyramidalEncoder(nn.Module):
    def __init__(self, in_channels=3, gcn_channels=64, num_stgcn_layers=3,
                 lstm_hidden=192, num_nodes=TOTAL_N, dropout=0.25):
        super().__init__()
        A = build_adjacency()
        A_norm = normalize_adjacency(A)

        layers = []
        c_in = in_channels
        for _ in range(num_stgcn_layers):
            layers.append(STGCNBlock(c_in, gcn_channels, A_norm, dropout=dropout))
            c_in = gcn_channels
        self.stgcn_layers = nn.ModuleList(layers)

        self.pyramid = PyramidalLSTMEncoder(
            input_size=gcn_channels * num_nodes,        # 12,480
            hidden=lstm_hidden,
            dropout=dropout,
        )

    def forward(self, x, mask):
        for layer in self.stgcn_layers:
            x = layer(x)
        B, T, N, C = x.shape
        x = x.reshape(B, T, N * C)

        lengths = mask.sum(dim=1).clamp(min=1).long()
        x = x * mask.unsqueeze(-1)                      # zero padded frames
        return self.pyramid(x, lengths)                 # (outputs, (h, c), new_mask)


# =============================================================================
# Attention + Decoder (unchanged)
# =============================================================================
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, encoder_mask):
        scores = torch.bmm(self.attn(decoder_hidden), encoder_outputs.transpose(1, 2))
        scores = scores.masked_fill(~encoder_mask.unsqueeze(1), float("-inf"))
        all_masked = ~encoder_mask.any(dim=1)
        if all_masked.any():
            scores[all_masked] = 0.0
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights, encoder_outputs)
        return context, weights


class LSTMDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=192, hidden_dim=192,
                 encoder_hidden=192, dropout=0.35):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.attention = Attention(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim * 2, vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.bridge_h = nn.Linear(encoder_hidden, hidden_dim)
        self.bridge_c = nn.Linear(encoder_hidden, hidden_dim)

    def forward(self, target_tokens, encoder_hidden_state, encoder_outputs, encoder_mask):
        h_n, c_n = encoder_hidden_state
        h0 = self.bridge_h(h_n)
        c0 = self.bridge_c(c_n)

        embedded = self.dropout(self.embedding(target_tokens))
        lstm_out, _ = self.lstm(embedded, (h0, c0))

        context, _ = self.attention(lstm_out, encoder_outputs, encoder_mask)
        combined = torch.cat((lstm_out, context), dim=-1)
        logits = self.output_proj(combined)
        return logits


# =============================================================================
# Full network (Model 2) + generation (same strategy as base)
# =============================================================================
class STGCNPyramidalSignTranslator(nn.Module):
    def __init__(self, vocab_size, in_channels=3, gcn_channels=64, num_stgcn_layers=3,
                 lstm_hidden=192, embed_dim=192, dropout_enc=0.25, dropout_dec=0.35):
        super().__init__()
        self.encoder = STGCNPyramidalEncoder(
            in_channels=in_channels,
            gcn_channels=gcn_channels,
            num_stgcn_layers=num_stgcn_layers,
            lstm_hidden=lstm_hidden,
            dropout=dropout_enc,
        )
        self.decoder = LSTMDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=lstm_hidden,
            encoder_hidden=lstm_hidden,
            dropout=dropout_dec,
        )

    def forward(self, source_videos, source_mask, target_tokens):
        # NOTE: the encoder returns the UPDATED (shortened) mask; the decoder's
        # attention must use it, not the original frame-level source_mask.
        enc_outputs, enc_hidden, enc_mask = self.encoder(source_videos, source_mask)
        logits = self.decoder(target_tokens, enc_hidden, enc_outputs, enc_mask)
        return logits

    @torch.no_grad()
    def generate(self, source_videos, source_mask, sos_idx, eos_idx, max_len=50,
                 temperature=0.8, top_p=0.9, repetition_penalty=1.3):
        """
        Auto-regressive decoding with Temperature, Nucleus (Top-p) sampling and
        Repetition Penalty (same strategy as the base model, vectorised).
        """
        self.eval()
        device = source_videos.device
        B = source_videos.size(0)

        enc_outputs, enc_hidden, enc_mask = self.encoder(source_videos, source_mask)

        h = self.decoder.bridge_h(enc_hidden[0])
        c = self.decoder.bridge_c(enc_hidden[1])

        generated_tokens = torch.full((B, 1), sos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            current_tokens = generated_tokens[:, -1:]
            embedded = self.decoder.dropout(self.decoder.embedding(current_tokens))

            lstm_out, (h, c) = self.decoder.lstm(embedded, (h, c))
            context, _ = self.decoder.attention(lstm_out, enc_outputs, enc_mask)
            combined = torch.cat((lstm_out, context), dim=-1)
            logits = self.decoder.output_proj(combined).squeeze(1)  # (B, vocab)

            # ---- Repetition penalty (skip PAD = 0) ----
            seen = torch.zeros_like(logits, dtype=torch.bool)
            seen.scatter_(1, generated_tokens, True)
            seen[:, 0] = False
            penalised = torch.where(logits < 0,
                                    logits * repetition_penalty,
                                    logits / repetition_penalty)
            logits = torch.where(seen, penalised, logits)

            # ---- Temperature ----
            logits = logits / max(temperature, 1e-5)

            # ---- Nucleus (Top-p) filtering ----
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_remove = cum_probs > top_p
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()  # keep first over p
            sorted_remove[..., 0] = False
            remove = torch.zeros_like(sorted_remove).scatter(1, sorted_idx, sorted_remove)
            logits = logits.masked_fill(remove, float("-inf"))

            # ---- Sample ----
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            next_token = torch.where(finished.unsqueeze(1),
                                     torch.zeros_like(next_token), next_token)

            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
            finished |= (next_token.squeeze(1) == eos_idx)
            if finished.all():
                break

        return generated_tokens


# =============================================================================
# Quick self-test:  python lstm_model2_pyramidal.py
# =============================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    VOCAB = 3000
    model = STGCNPyramidalSignTranslator(vocab_size=VOCAB)
    n_total = sum(p.numel() for p in model.parameters())
    n_extra = sum(p.numel() for p in
                  list(model.encoder.pyramid.lstm2.parameters())
                  + list(model.encoder.pyramid.lstm3.parameters()))
    print(f"total params : {n_total / 1e6:.2f}M")
    print(f"pyramid extra (layers 2+3): {n_extra / 1e6:.2f}M")

    B, T = 3, 47                                   # odd T on purpose
    x = torch.randn(B, T, TOTAL_N, 3)
    lengths = torch.tensor([47, 30, 5])
    mask = lengths_to_mask(lengths, T)
    tgt = torch.randint(4, VOCAB, (B, 12))

    enc_out, (h, c), enc_mask = model.encoder(x, mask)
    print("encoder out :", tuple(enc_out.shape), " h:", tuple(h.shape),
          " new lengths:", enc_mask.sum(1).tolist())      # expect ceil(ceil(len/2)/2)
    print("logits      :", tuple(model(x, mask, tgt).shape))
    print("generate    :", tuple(model.generate(x, mask, sos_idx=1, eos_idx=2).shape))
