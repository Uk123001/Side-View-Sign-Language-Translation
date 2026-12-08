"""
MODEL 1 (Spatial): dual-stream adaptive ST-GCN + LSTM + attention for sign language translation.

Changes vs the v7 Model 2 file (everything else is identical):
  * graph:  A_eff = A_fixed + B per ST-GCN block, B (195x195) learnable, initialised to ZERO
  * streams: joint stream + bone stream (bone = child - parent), second ST-GCN with its own weights,
             the two 64-channel outputs are SUMMED per node  ->  flatten stays 195*64 = 12,480
  * ablation flags: adaptive / use_bone / share_B

Node layout - N = 195:
    33  pose landmarks
    21  left hand
    21  right hand
    120 face landmarks (every 4th of the original 478)
C = 3 (x, y, z)
"""

import collections
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# Node layout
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

FACE_REF_NODE = 0   # face nodes' bone parent = pose nose (the "face reference node")


def node_name(i):
    if i < LHAND_START:
        return f"pose[{i}]"
    if i < RHAND_START:
        return f"handL[{i - LHAND_START}]"
    if i < FACE_START:
        return f"handR[{i - RHAND_START}]"
    return f"face[{i - FACE_START}]"


def node_group(i):
    return "pose" if i < LHAND_START else "hand" if i < FACE_START else "face"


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
    D_inv_sqrt = np.zeros_like(D)
    np.power(D, -0.5, out=D_inv_sqrt, where=D > 0)
    D_mat = np.diag(D_inv_sqrt)
    return D_mat @ A @ D_mat


# The pose edge list has no edges joining the head chain (0-8) / mouth (9, 10) to the body, so a
# spanning tree needs a few extra *tree-only* links (they do NOT change the ST-GCN adjacency A).
BONE_ROOT = 11                                   # left shoulder
BONE_TREE_LINKS = [(11, 0), (0, 9), (0, 10)]     # shoulder -> nose -> mouth corners


def build_bone_parents(A, root=BONE_ROOT, face_ref=FACE_REF_NODE):
    """
    Spanning tree of the existing adjacency -> parent index for every node.
      bone[v] = joint[v] - joint[parents[v]]
    Pose + hands: BFS from the root over the existing edges (+ the tree-only links above);
    hands are reached via the wrist connectors.
    Face nodes: parent = face reference node (pose nose).  Root: parent = itself (bone = 0).
    """
    adj = (A + A.T) > 0
    np.fill_diagonal(adj, False)
    for u, v in BONE_TREE_LINKS:
        adj[u, v] = adj[v, u] = True

    parents = np.full(TOTAL_N, -1, dtype=np.int64)
    visited = np.zeros(TOTAL_N, dtype=bool)
    visited[root] = True
    queue = collections.deque([root])
    while queue:
        u = queue.popleft()
        for v in np.nonzero(adj[u])[0]:
            if v >= FACE_START:
                continue
            if not visited[v]:
                visited[v] = True
                parents[v] = u
                queue.append(v)

    parents[FACE_START:] = face_ref
    unreached = [i for i in range(FACE_START) if not visited[i]]
    if unreached:
        parents[unreached] = root
    parents[root] = root
    return parents


# =============================================================================
# Adaptive ST-GCN block / stream
# =============================================================================
class AGCNBlock(nn.Module):
    """Graph conv (linear + A_eff) -> temporal conv (k=9) -> BN -> +residual -> ReLU -> dropout.
    Same layers / parameter shapes as the original STGCNBlock; only the adjacency is passed in."""
    def __init__(self, in_channels, out_channels, temporal_kernel=9, dropout=0.25):
        super().__init__()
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

    def forward(self, x, A):                      # x: (B, T, N, C)   A: (N, N)
        res = self.residual(x)
        x = self.gcn_weight(x)
        x = torch.einsum("btnc,nm->btmc", x, A)
        x = x.permute(0, 3, 1, 2)
        x = self.tcn(x)
        x = self.bn(x)
        x = x.permute(0, 2, 3, 1)
        x = self.dropout(self.relu(x + res))
        return x


class AGCNStream(nn.Module):
    def __init__(self, in_channels=3, gcn_channels=64, num_layers=3,
                 dropout=0.25, adaptive=True, num_nodes=TOTAL_N):
        super().__init__()
        blocks = []
        c_in = in_channels
        for _ in range(num_layers):
            blocks.append(AGCNBlock(c_in, gcn_channels, dropout=dropout))
            c_in = gcn_channels
        self.blocks = nn.ModuleList(blocks)
        # learnable B per block, zero-initialised -> training starts from the fixed anatomical graph
        self.B = nn.ParameterList(
            [nn.Parameter(torch.zeros(num_nodes, num_nodes)) for _ in range(num_layers)]
        ) if adaptive else None

    def forward(self, x, A, B_override=None):
        Bs = B_override if B_override is not None else self.B
        for i, blk in enumerate(self.blocks):
            A_eff = A if Bs is None else A + Bs[i]
            x = blk(x, A_eff)
        return x


class STGCNLSTMEncoder(nn.Module):
    def __init__(self, in_channels=3, gcn_channels=64, num_stgcn_layers=3,
                 lstm_hidden=192, num_nodes=TOTAL_N, dropout=0.25,
                 adaptive=True, use_bone=True, share_B=False):
        super().__init__()
        self.use_bone = use_bone
        self.adaptive = adaptive
        self.share_B = share_B

        A_raw = build_adjacency()
        A_norm = normalize_adjacency(A_raw)
        self.register_buffer("A", torch.from_numpy(A_norm).float())
        self.register_buffer("parents", torch.from_numpy(build_bone_parents(A_raw)).long())

        self.joint_stream = AGCNStream(in_channels, gcn_channels, num_stgcn_layers,
                                       dropout, adaptive, num_nodes)
        if use_bone:
            self.bone_stream = AGCNStream(in_channels, gcn_channels, num_stgcn_layers, dropout,
                                          adaptive=(adaptive and not share_B), num_nodes=num_nodes)

        self.lstm = nn.LSTM(
            input_size=gcn_channels * num_nodes,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )

    @torch.no_grad()
    def make_bones(self, x):                      # x: (B, T, N, 3)
        valid = x.abs().sum(dim=-1) > 0           # detected and not padding
        bone = x - x[:, :, self.parents, :]       # child - parent
        bvalid = valid & valid[:, :, self.parents]  # drop the bone if either end is missing
        return bone * bvalid.unsqueeze(-1)

    def forward(self, x, mask=None):
        fj = self.joint_stream(x, self.A)
        if self.use_bone:
            bones = self.make_bones(x)
            B_over = self.joint_stream.B if (self.share_B and self.adaptive) else None
            fb = self.bone_stream(bones, self.A, B_override=B_over)
            x = fj + fb                           # sum of the two 64-channel outputs per node
        else:
            x = fj

        B, T, N, C = x.shape
        x = x.reshape(B, T, N * C)

        if mask is not None:
            lengths = mask.sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False)
            packed_out, (h_n, c_n) = self.lstm(packed)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=T)
        else:
            outputs, (h_n, c_n) = self.lstm(x)

        return outputs, (h_n, c_n)

    @torch.no_grad()
    def learned_edges(self, block=-1, k=15):
        """Strongest connections the model ADDED on top of the fixed graph (matrix B)."""
        if self.joint_stream.B is None:
            return []
        Bm = self.joint_stream.B[block].detach().cpu().numpy()
        Bm = (Bm + Bm.T) / 2
        np.fill_diagonal(Bm, 0)
        iu = np.triu_indices(TOTAL_N, 1)
        vals = Bm[iu]
        top = np.argsort(-np.abs(vals))[:k]
        return [(node_name(int(iu[0][t])), node_name(int(iu[1][t])), float(vals[t]),
                 f"{node_group(int(iu[0][t]))}-{node_group(int(iu[1][t]))}") for t in top]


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
# Combined Full Network Module + Advanced Generation Strategy
# =============================================================================
class STGCNSignTranslator(nn.Module):
    def __init__(self, vocab_size, in_channels=3, gcn_channels=64, num_stgcn_layers=3,
                 lstm_hidden=192, embed_dim=192, dropout_enc=0.25, dropout_dec=0.35,
                 adaptive=True, use_bone=True, share_B=False):
        super().__init__()
        self.encoder = STGCNLSTMEncoder(
            in_channels=in_channels,
            gcn_channels=gcn_channels,
            num_stgcn_layers=num_stgcn_layers,
            lstm_hidden=lstm_hidden,
            dropout=dropout_enc,
            adaptive=adaptive,
            use_bone=use_bone,
            share_B=share_B,
        )
        self.decoder = LSTMDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=lstm_hidden,
            encoder_hidden=lstm_hidden,
            dropout=dropout_dec
        )

    def forward(self, source_videos, source_mask, target_tokens):
        enc_outputs, enc_hidden = self.encoder(source_videos, source_mask)
        logits = self.decoder(target_tokens, enc_hidden, enc_outputs, source_mask)
        return logits

    @torch.no_grad()
    def generate(self, source_videos, source_mask, sos_idx, eos_idx, max_len=50,
                 temperature=0.8, top_p=0.9, repetition_penalty=1.3):
        """
        Auto-regressive decoding with Temperature, Nucleus (Top-p) sampling and Repetition Penalty.
        """
        self.eval()
        device = source_videos.device
        B = source_videos.size(0)

        enc_outputs, enc_hidden = self.encoder(source_videos, source_mask)

        h = self.decoder.bridge_h(enc_hidden[0])
        c = self.decoder.bridge_c(enc_hidden[1])

        generated_tokens = torch.full((B, 1), sos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            current_tokens = generated_tokens[:, -1:]
            embedded = self.decoder.dropout(self.decoder.embedding(current_tokens))

            lstm_out, (h, c) = self.decoder.lstm(embedded, (h, c))
            context, _ = self.decoder.attention(lstm_out, enc_outputs, source_mask)
            combined = torch.cat((lstm_out, context), dim=-1)
            logits = self.decoder.output_proj(combined).squeeze(1)  # (B, vocab_size)

            # Repetition penalty on every token already generated (skip padding)
            for b in range(B):
                for previous_token in set(generated_tokens[b].tolist()):
                    if previous_token == 0:
                        continue
                    if logits[b, previous_token] < 0:
                        logits[b, previous_token] *= repetition_penalty
                    else:
                        logits[b, previous_token] /= repetition_penalty

            # Temperature
            logits = logits / max(temperature, 1e-5)

            # Nucleus (top-p) filtering
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_remove = cumulative_probs > top_p
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()   # keep the first token over top_p
            sorted_remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_indices, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # finished sequences emit padding
            next_token = torch.where(finished.unsqueeze(1), torch.zeros_like(next_token), next_token)
            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
            finished |= (next_token.squeeze(1) == eos_idx)
            if finished.all():
                break

        return generated_tokens