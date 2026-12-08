# ============================================ CONFIG ============================================
# Identical in the three notebooks except RUN_EXPERIMENTS.
import os, gc, math, time, json, random
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

RUN_EXPERIMENTS = [5, 6]                     # Person 1 -> [1, 2] | Person 2 -> [3, 4] | Person 3 -> [5, 6]
EXPERIMENTS = {                              # id: (pre-decoder attention, decoder attention)   [Stage 10 table]
    1: ("bahdanau",  "bahdanau"),
    2: ("bahdanau",  "multihead"),
    3: ("multihead", "bahdanau"),
    4: ("multihead", "multihead"),
    5: ("coverage",  "coverage"),
    6: ("coverage",  "multihead"),
}

# ---- paths ----
ROOT       = Path(__file__).resolve().parent             # contains <split>_kp65_clean\ and stage_outputs\
OUT_ROOT   = ROOT / "stage_outputs"                      # <OUT_ROOT>\<split>\stage3_cnn512\<clip>.npy
TRAIN_CSV  = ROOT / "how2sign_train.csv"                 # tab separated (SENTENCE_NAME, SENTENCE)
VAL_CSV    = ROOT / "how2sign_val.csv"
TOK_PREFIX = str(ROOT / "slt_sp")                        # slt_sp.model / slt_sp.vocab  (the team's shared tokenizer)
EXP_DIR    = ROOT / "experiments"                        # checkpoints, history, summaries are written here

# ---- data (our actual pipeline) ----
MAX_FRAMES   = 200                 # clips longer than this (after frame skipping) are sampled uniformly
MAX_TGT      = 48                  # target tokens incl. EOS; longer sentences are truncated for training
VIDEO_ASPECT = 640 / 360
INTERP_GAP   = 3
USE_Z        = True
NUM_WORKERS  = 0                   # 0 is the safe choice on Windows; try 2 if the GPU is waiting for data
BATCH_SIZE   = 16
BUCKET_BY_LENGTH = True            # batches of similar-length clips -> much less zero padding in the ST-GCN (speed only)
EVAL_BS      = 8

# ---- encoder (Stages 3-6, as in the Stages 1-6 notebook) ----
D_MODEL, CNN_DIM, LSTM_LAYERS, DROPOUT, CROSS_ATTN = 256, 512, 2, 0.2, False

# ---- tokenizer ----
TOK_VOCAB = 3000                   # SentencePiece unigram, train split only; PAD 0, BOS 1, EOS 2, UNK 3

# ---- Stage 7 decoder / attention ----
HEADS, D_ATT, ATTN_DROPOUT = 4, 256, 0.1
COVERAGE_LOSS_W = 0.1              # only used by 'coverage' attention (Exp 5, 6). Not in the shared config -> team to confirm
TF_RATIO = 1.0                     # teacher forcing: 1.0 = always feed the ground-truth previous token

# ---- Stage 8 contrastive (selected values) ----
LAMBDA_TOKEN, LAMBDA_SENT, TAU, D_C = 0.1, 0.1, 0.1, 128

# ---- Stage 9 training ----
LR, WEIGHT_DECAY, CLIP, LABEL_SMOOTHING = 3e-4, 0.01, 1.0, 0.1       # AdamW + AMP
MIN_EPOCHS = 20                    # early stopping may not stop before this epoch
MAX_EPOCHS = 25                 # hard limit AND length of the cosine schedule (team decision)
PATIENCE   = 8                     # stop after this many epochs without a better val BLEU-4 (only after MIN_EPOCHS)
WARMUP_STEPS, MIN_LR_RATIO = 500, 0.05
SEED, RESUME = 0, True

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
torch.backends.cudnn.benchmark = False

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(SEED)
EXP_DIR.mkdir(parents=True, exist_ok=True)
print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if USE_AMP else "NO GPU FOUND")
print("will run:", {i: EXPERIMENTS[i] for i in RUN_EXPERIMENTS})

# slt_data.py (Stage 1-2 data code) must sit next to this notebook
from slt_data import *
assert N_KP == 65 and N_CH == 8
A_np, PARENT_np = build_adjacency()
print("landmarks:", N_KP, "| channels:", N_CH, "| adjacency:", A_np.shape)

# ===== Stage 3 projection (VisualProjection): copied VERBATIM from slt_stages_1_to_6.ipynb (do not edit) =====
class VisualProjection(nn.Module):
    # F_v = W_v F_CNN + b_v   (512 -> 256), plus LayerNorm and dropout
    def __init__(self, d_in=CNN_DIM, d_out=D_MODEL, dropout=DROPOUT):
        super().__init__()
        self.proj, self.norm, self.drop = nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.Dropout(dropout)

    def forward(self, f):                                        # (B,T,512) -> (B,T,256)
        return self.drop(self.norm(self.proj(f.float())))

# ===== Stage 4 dual-stream adaptive ST-GCN: copied VERBATIM from slt_stages_1_to_6.ipynb (do not edit) =====
from torch.utils.checkpoint import checkpoint
class MaskedBatchNorm(nn.Module):
    """BatchNorm whose statistics use real frames only. x (N,C,T,V), tm (N,1,T,1) float (1 = real). Output is re-masked."""
    def __init__(self, c, momentum=0.1, eps=1e-5):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))
        self.register_buffer("running_mean", torch.zeros(c))
        self.register_buffer("running_var", torch.ones(c))
        self.momentum, self.eps = momentum, eps

    def forward(self, x, tm):
        xf, m = x.float(), tm.float()
        if self.training:
            cnt = (m.sum() * x.size(-1)).clamp(min=1)
            mean = (xf * m).sum((0, 2, 3)) / cnt
            var = (((xf - mean[None, :, None, None]) ** 2) * m).sum((0, 2, 3)) / cnt
            with torch.no_grad():   # never store inf / NaN in the running statistics
                ok = torch.isfinite(mean) & torch.isfinite(var)
                self.running_mean.copy_(torch.where(ok, torch.lerp(self.running_mean, mean.detach(), self.momentum), self.running_mean))
                self.running_var.copy_(torch.where(ok, torch.lerp(self.running_var, var.detach(), self.momentum), self.running_var))
        else:
            mean, var = self.running_mean, self.running_var
        y = (xf - mean[None, :, None, None]) * torch.rsqrt(var[None, :, None, None] + self.eps)
        y = y * self.weight[None, :, None, None] + self.bias[None, :, None, None]
        return (y * m).to(x.dtype)


class AdaptiveGraphConv(nn.Module):
    # spatial graph convolution with a fixed, a learned and a data-dependent adjacency (padding-aware)
    def __init__(self, c_in, c_out, A, inter_ratio=4):
        super().__init__()
        K, V, _ = A.shape
        inter = max(c_out // inter_ratio, 8)
        self.K = K
        self.register_buffer("A_phys", torch.as_tensor(A, dtype=torch.float32))
        self.A_learn = nn.Parameter(torch.zeros(K, V, V))
        self.alpha = nn.Parameter(torch.zeros(1))
        self.theta = nn.ModuleList([nn.Conv2d(c_in, inter, 1) for _ in range(K)])
        self.phi = nn.ModuleList([nn.Conv2d(c_in, inter, 1) for _ in range(K)])
        self.proj = nn.ModuleList([nn.Conv2d(c_in, c_out, 1) for _ in range(K)])
        self.bn = MaskedBatchNorm(c_out)

    def forward(self, x, tm):                                    # x (N,C,T,V), tm (N,1,T,1)
        N, C, T, V = x.shape
        n_real = tm.sum((1, 2, 3)).clamp(min=1)                  # real frames per clip (N,)
        xf, out = x.reshape(N, C * T, V), 0
        for k in range(self.K):
            q = self.theta[k](x)
            q = (q * tm.to(q.dtype)).permute(0, 3, 1, 2).reshape(N, V, -1)    # padded frames contribute 0
            kk = self.phi[k](x)
            kk = (kk * tm.to(kk.dtype)).reshape(N, -1, V)
            inter = q.size(-1) // T
            scale = torch.sqrt(inter * n_real).view(N, 1, 1)     # sqrt(inter * real T), not padded T
            A_ad = torch.softmax(torch.bmm(q, kk).float() / scale, dim=-2)
            Ak = self.A_phys[k] + self.A_learn[k] + self.alpha * A_ad          # (N, V, V)
            out = out + self.proj[k](torch.bmm(xf, Ak).reshape(N, C, T, V))
        return self.bn(out, tm)                                  # masked stats + padded frames back to 0


class STGCNBlock(nn.Module):
    def __init__(self, c_in, c_out, A, kt=9, dropout=0.1):
        super().__init__()
        self.gcn = AdaptiveGraphConv(c_in, c_out, A)
        self.tconv = nn.Conv2d(c_out, c_out, (kt, 1), padding=(kt // 2, 0))
        self.tbn, self.drop = MaskedBatchNorm(c_out), nn.Dropout(dropout)
        self.rconv = None if c_in == c_out else nn.Conv2d(c_in, c_out, 1)
        self.rbn = None if c_in == c_out else MaskedBatchNorm(c_out)

    def forward(self, x, tm):
        h = F.relu(self.gcn(x, tm))                              # already 0 on padding -> the 9-tap conv sees true zeros, as at a real clip end
        h = self.drop(self.tbn(self.tconv(h), tm))
        r = x if self.rconv is None else self.rbn(self.rconv(x), tm)
        return F.relu(h + r) * tm.to(h.dtype)


class STGCNStream(nn.Module):
    def __init__(self, A, c_in=N_CH, channels=(64, 64, 128, 128, 256), dropout=0.1):
        super().__init__()
        V = A.shape[1]
        self.data_bn = MaskedBatchNorm(c_in * V)
        cs = (c_in,) + tuple(channels)
        self.blocks = nn.ModuleList([STGCNBlock(cs[i], cs[i + 1], A, dropout=dropout) for i in range(len(channels))])
        self.node_score = nn.Linear(channels[-1], 1)

    def forward(self, x, tmask, node_mask):                      # x (N,T,V,C) | tmask (N,T) bool | node_mask (N,T,V)
        N, T, V, C = x.shape
        tm = tmask[:, None, :, None].float()                     # (N,1,T,1)
        x = x * tmask[:, :, None, None].to(x.dtype)
        x = self.data_bn(x.permute(0, 2, 3, 1).reshape(N, V * C, T, 1), tm)      # statistics over real frames only
        x = x.reshape(N, V, C, T).permute(0, 2, 3, 1)            # (N,C,T,V)
        for blk in self.blocks:
            if self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, tm, use_reentrant=False)   # recompute activations in backward: big memory saving
            else:
                x = blk(x, tm)
        h = x.permute(0, 2, 3, 1)                                # (N,T,V,C)
        w = self.node_score(h).squeeze(-1).float().masked_fill(~node_mask, -1e4)
        w = torch.softmax(w, dim=-1).to(h.dtype)                 # attention over the landmarks that are present
        return (h * w.unsqueeze(-1)).sum(2) * tmask[..., None].to(h.dtype)    # (N,T,C)


class DualStreamAdaptiveSTGCN(nn.Module):
    def __init__(self, d_out=D_MODEL, channels=(64, 64, 128, 128, 256), dropout=0.1):
        super().__init__()
        A, parent = build_adjacency()
        self.register_buffer("parent", torch.as_tensor(parent, dtype=torch.long))
        self.joint = STGCNStream(A, N_CH, channels, dropout)
        self.bone = STGCNStream(A, N_CH, channels, dropout)
        self.fuse = nn.Sequential(nn.Linear(2 * channels[-1], d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(dropout))

    def bone_input(self, kp):                                    # (N,T,V,8) -> (N,T,V,8)
        xyz, m, c = kp[..., :3], kp[..., 6:7], kp[..., 7:8]
        p = self.parent
        bm = m * m[:, :, p]                                      # a bone exists only if both end points exist
        bone = (xyz - xyz[:, :, p]) * bm                         # b_i = P_i - P_parent(i); root bone = 0
        bvel = torch.zeros_like(bone)
        bvel[:, 1:] = (bone[:, 1:] - bone[:, :-1]) * (bm[:, 1:] * bm[:, :-1])
        return torch.cat([bone, bvel, bm, torch.minimum(c, c[:, :, p])], dim=-1)

    def forward(self, kp, tmask, return_streams=False):         # kp (B,T,65,8), tmask (B,T) bool -> F_k (B,T,256)
        kp = kp * tmask[:, :, None, None].to(kp.dtype)
        bone = self.bone_input(kp)
        f_j = self.joint(kp, tmask, kp[..., 6] > 0)
        f_b = self.bone(bone, tmask, bone[..., 6] > 0)
        f_k = self.fuse(torch.cat([f_j, f_b], dim=-1)) * tmask[..., None].to(f_j.dtype)
        return (f_k, f_j, f_b) if return_streams else f_k

# ===== Stage 5 gated cross-modal fusion: copied VERBATIM from slt_stages_1_to_6.ipynb (do not edit) =====
class GatedCrossModalFusion(nn.Module):
    def __init__(self, d=D_MODEL, heads=4, cross_attn=CROSS_ATTN, dropout=0.1):
        super().__init__()
        self.cross_attn = cross_attn
        if cross_attn:
            self.v2k = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.k2v = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.nv, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.gate = nn.Linear(2 * d, d)
        self.norm, self.drop = nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, f_v, f_k, pad_mask=None):                  # (B,T,256) each; pad_mask (B,T) True = padding
        if self.cross_attn:
            a_v = self.v2k(f_v, f_k, f_k, key_padding_mask=pad_mask, need_weights=False)[0]
            a_k = self.k2v(f_k, f_v, f_v, key_padding_mask=pad_mask, need_weights=False)[0]
            f_v, f_k = self.nv(f_v + a_v), self.nk(f_k + a_k)
        g = torch.sigmoid(self.gate(torch.cat([f_v, f_k], dim=-1)))
        fused = self.norm(self.drop(g * f_v + (1 - g) * f_k))
        return fused, g                                          # g close to 1 -> trust the RGB stream

# ===== Stage 6 LSTM temporal encoder + SLTEncoder: copied VERBATIM from slt_stages_1_to_6.ipynb (do not edit) =====
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class LSTMEncoder(nn.Module):
    def __init__(self, d_in=D_MODEL, hidden=D_MODEL, layers=LSTM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)

    def forward(self, x, lengths):                               # x (B,T,256), lengths (B,)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, c) = self.lstm(packed)
        memory, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return memory, h, c                                      # memory (B,T,256) | h, c (layers,B,256)


class SLTEncoder(nn.Module):
    # Stages 3 (projection) -> 4 -> 5 -> 6.   feats (B,T,512) cached ResNet-18 | kp (B,T,65,8) | lengths (B,)
    def __init__(self):
        super().__init__()
        self.visual = VisualProjection()
        self.skeleton = DualStreamAdaptiveSTGCN()
        self.fusion = GatedCrossModalFusion()
        self.encoder = LSTMEncoder()

    def forward(self, feats, kp, lengths, return_streams=False):
        B, T = kp.shape[:2]
        tmask = torch.arange(T, device=kp.device)[None, :] < lengths[:, None].to(kp.device)      # (B,T) True = real frame
        f_v = self.visual(feats) * tmask[..., None]                                              # (B,T,256)
        if return_streams:
            f_k, f_j, f_b = self.skeleton(kp, tmask, True)                                       # (B,T,256) each
        else:
            f_k, f_j, f_b = self.skeleton(kp, tmask), None, None
        fused, gate = self.fusion(f_v, f_k, ~tmask)                                              # (B,T,256)
        memory, h, c = self.encoder(fused, lengths)
        return dict(memory=memory, h_T=h[-1], c_T=c[-1], h=h, c=c, fused=fused, F_v=f_v, F_k=f_k, F_j=f_j, F_b=f_b,
                    gate=gate, mask=tmask)

# ===== Tokenizer: SentencePiece unigram, vocab 3000, trained on the TRAIN split only =====
import sentencepiece as spm

if not Path(TOK_PREFIX + ".model").exists():                     # normally it already exists -> everybody uses the same file
    texts = sorted(set(load_labels(TRAIN_CSV).values()))
    (ROOT / "tok_train.txt").write_text("\n".join(t.replace("\n", " ") for t in texts), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(ROOT / "tok_train.txt"), model_prefix=TOK_PREFIX, vocab_size=TOK_VOCAB, model_type="unigram",
        character_coverage=1.0, pad_id=0, bos_id=1, eos_id=2, unk_id=3, normalization_rule_name="nmt_nfkc_cf")


class SPTokenizer:
    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.vocab_size = self.sp.get_piece_size()
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = 0, 1, 2, 3

    def encode(self, text):                                      # no BOS/EOS (added in prepare_batch)
        return self.sp.encode(text)

    def decode(self, ids):
        return self.sp.decode([i for i in ids if i > 3])


TOKENIZER = SPTokenizer(TOK_PREFIX + ".model")
PAD, BOS, EOS, UNK = 0, 1, 2, 3
assert (TOKENIZER.sp.pad_id(), TOKENIZER.sp.bos_id(), TOKENIZER.sp.eos_id(), TOKENIZER.sp.unk_id()) == (PAD, BOS, EOS, UNK)
assert TOKENIZER.vocab_size == TOK_VOCAB, TOKENIZER.vocab_size
print("tokenizer OK | vocab", TOKENIZER.vocab_size)

# ===== data: one dataset per split, length-bucketed batches =====
def clip_lengths(split, files):
    """number of kept frames per clip (cached in a json), used for length bucketing only."""
    cache = EXP_DIR / f"lengths_{split}.json"
    d = json.loads(cache.read_text()) if cache.exists() else {}
    miss = [p for p in files if p.stem not in d]
    for p in tqdm(miss, desc=f"lengths {split}", disable=not miss):
        with np.load(p) as z:
            d[p.stem] = int(len(z["frame_indices"]))
    if miss:
        cache.write_text(json.dumps(d))
    return np.array([min(d[p.stem], MAX_FRAMES) for p in files])


def build_split(split, csv_path):
    labels = load_labels(csv_path)
    ds = SLTKeypointFeatureDataset(ROOT / f"{split}_kp65_clean", OUT_ROOT / split / "stage3_cnn512", labels,
                                   MAX_FRAMES, VIDEO_ASPECT, INTERP_GAP, USE_Z)
    ds.files = [p for p in ds.files if labels.get(clip_key(p.stem), "").strip()]          # keep clips that have a sentence
    assert len(ds.files) > 0, f"no {split} clips with keypoints + cached CNN features + a sentence: check the paths in cell 1"
    return ds, clip_lengths(split, ds.files)


class BucketBatchSampler:
    """epoch-seeded random batches. bucket=True: shuffle, cut into pools of 50 batches, sort each pool by length, cut into
    batches, shuffle the batches -> similar-length clips share a batch (less padding), order still random."""
    def __init__(self, lengths, batch_size, seed, bucket=True, pool_mult=50):
        self.lengths, self.bs, self.seed, self.bucket, self.pool = np.asarray(lengths), batch_size, seed, bucket, batch_size * pool_mult
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(len(self.lengths) / self.bs)

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        idx, batches = rng.permutation(len(self.lengths)), []
        step = self.pool if self.bucket else len(idx)
        for i in range(0, len(idx), step):
            chunk = idx[i:i + step]
            if self.bucket:
                chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batches += [chunk[j:j + self.bs].tolist() for j in range(0, len(chunk), self.bs)]
        if self.bucket:
            rng.shuffle(batches)
        return iter(batches)


def sorted_batches(lengths, batch_size):
    order = np.argsort(np.asarray(lengths), kind="stable")
    return [order[i:i + batch_size].tolist() for i in range(0, len(order), batch_size)]


def prepare_batch(raw):
    """collated CPU batch (slt_data.collate_fn) + tokenised sentences -> batch on the GPU.
    tin = BOS + ids (decoder input) | tout = ids + EOS (target) | ntok = number of real tokens (without BOS/EOS)."""
    ids = [TOKENIZER.encode(t)[:MAX_TGT - 1] or [UNK] for t in raw["texts"]]
    B, L = len(ids), max(len(x) for x in ids) + 1
    tin, tout = torch.full((B, L), PAD), torch.full((B, L), PAD)
    for j, x in enumerate(ids):
        tin[j, :len(x) + 1] = torch.tensor([BOS] + x)
        tout[j, :len(x) + 1] = torch.tensor(x + [EOS])
    return dict(kp=raw["kp"].to(DEVICE, non_blocking=True), feats=raw["feats"].to(DEVICE, non_blocking=True),
                lengths=raw["lengths"].to(DEVICE), tin=tin.to(DEVICE), tout=tout.to(DEVICE),
                ntok=torch.tensor([len(x) for x in ids], device=DEVICE), texts=raw["texts"])


train_ds, train_len = build_split("train", TRAIN_CSV)
val_ds, val_len = build_split("val", VAL_CSV)
train_sampler = BucketBatchSampler(train_len, BATCH_SIZE, SEED, bucket=BUCKET_BY_LENGTH)
loader_kw = dict(collate_fn=collate_fn, num_workers=NUM_WORKERS, pin_memory=USE_AMP, persistent_workers=NUM_WORKERS > 0)
train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **loader_kw)
val_loader = DataLoader(val_ds, batch_sampler=sorted_batches(val_len, EVAL_BS), **loader_kw)

n_tok = np.array([len(TOKENIZER.encode(t)) for t in (load_labels(TRAIN_CSV)[clip_key(p.stem)] for p in train_ds.files[:3000])])
print(f"train {len(train_ds)} clips ({len(train_sampler)} steps/epoch) | val {len(val_ds)} clips | mean T' {train_len.mean():.0f}, "
      f"{(train_len >= MAX_FRAMES).mean():.1%} at the {MAX_FRAMES}-frame cap | sentences truncated at {MAX_TGT - 1} tokens: {(n_tok > MAX_TGT - 1).mean():.1%}")

# ===== Stage 7: attention modules =====
class AdditiveAttention(nn.Module):
    """Bahdanau (additive) attention: e_i = v^T tanh(W_q q + W_k m_i).
    coverage=True adds the coverage term (See et al. 2017): e_i = v^T tanh(W_q q + W_k m_i + W_c cov_i), cov += alpha."""
    def __init__(self, d=D_MODEL, d_att=D_ATT, coverage=False):
        super().__init__()
        self.coverage = coverage
        self.Wq, self.Wk = nn.Linear(d, d_att, bias=False), nn.Linear(d, d_att)
        self.Wc = nn.Linear(1, d_att, bias=False) if coverage else None
        self.v = nn.Linear(d_att, 1, bias=False)

    def prepare(self, memory):                                   # keys are projected once per batch, not once per step
        return self.Wk(memory)

    def init_cov(self, B, T, device):
        return torch.zeros(B, T, device=device) if self.coverage else None

    def forward(self, q, memory, kp, mask, cov):                 # q (B,d) | kp (B,T,d_att) | mask (B,T) True = real frame
        x = self.Wq(q).unsqueeze(1) + kp
        if self.coverage:
            x = x + self.Wc(cov.unsqueeze(-1))
        e = self.v(torch.tanh(x)).squeeze(-1).float().masked_fill(~mask, -1e4)
        a = torch.softmax(e, dim=-1)                             # (B,T), 0 on padded frames
        ctx = torch.bmm(a.unsqueeze(1).to(memory.dtype), memory).squeeze(1)
        if not self.coverage:
            return ctx, None, None
        return ctx, cov + a, torch.minimum(a, cov).sum(-1)       # coverage penalty of this step: sum_i min(alpha_i, cov_i)


class MultiHeadAttention(nn.Module):
    """scaled dot-product attention with `heads` heads, one query per step (keys/values projected once per batch)."""
    def __init__(self, d=D_MODEL, heads=HEADS, dropout=ATTN_DROPOUT):
        super().__init__()
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.Wq, self.Wk, self.Wv, self.Wo = (nn.Linear(d, d) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def prepare(self, memory):
        B, T, _ = memory.shape
        split = lambda x: x.view(B, T, self.h, self.dk).transpose(1, 2)            # (B,h,T,dk)
        return split(self.Wk(memory)), split(self.Wv(memory))

    def init_cov(self, B, T, device):
        return None

    def forward(self, q, memory, kv, mask, cov):
        K, V = kv
        B = q.size(0)
        Q = self.Wq(q).view(B, self.h, 1, self.dk)
        e = (Q @ K.transpose(-1, -2)).squeeze(2).float() / math.sqrt(self.dk)      # (B,h,T)
        a = torch.softmax(e.masked_fill(~mask[:, None, :], -1e4), dim=-1)
        ctx = (self.drop(a).unsqueeze(2).to(V.dtype) @ V).squeeze(2)               # (B,h,dk)
        return self.Wo(ctx.reshape(B, -1)), None, None


def make_attention(kind):
    return {"bahdanau": lambda: AdditiveAttention(coverage=False),
            "coverage": lambda: AdditiveAttention(coverage=True),
            "multihead": lambda: MultiHeadAttention()}[kind]()

# ===== Stage 7: autoregressive LSTM decoder with a pre-decoder and a decoder attention =====
class AttnLSTMDecoder(nn.Module):
    """per step t:   ctx_pre  = PreAttn(h_{t-1}, M)                      (query = previous top-layer state)
                     h_t      = LSTM([emb(y_{t-1}) ; ctx_pre], h_{t-1})    (LSTM layers initialised with the encoder's h, c)
                     ctx_post = DecAttn(h_t, M)                            (query = current top-layer output)
                     logits_t = W [h_t ; ctx_post]"""
    def __init__(self, vocab, pad_id, pre_kind, dec_kind, d=D_MODEL, layers=LSTM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.layers = layers
        self.emb = nn.Embedding(vocab, d, padding_idx=pad_id)          # also the text-token embedding of the Stage 8 losses
        self.drop = nn.Dropout(dropout)
        self.pre, self.post = make_attention(pre_kind), make_attention(dec_kind)
        self.cells = nn.ModuleList([nn.LSTMCell(2 * d if i == 0 else d, d) for i in range(layers)])
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.Tanh(), nn.Dropout(dropout), nn.Linear(d, vocab))

    def init_state(self, enc):
        mem = enc["memory"]
        B, T = mem.shape[:2]
        return dict(h=[enc["h"][l] for l in range(self.layers)], c=[enc["c"][l] for l in range(self.layers)],
                    kp_pre=self.pre.prepare(mem), kp_post=self.post.prepare(mem),
                    cov_pre=self.pre.init_cov(B, T, mem.device), cov_post=self.post.init_cov(B, T, mem.device))

    def step(self, inp, st, enc):                                      # inp (B,) token ids -> logits (B,V), coverage penalty (B,) | None
        mem, mask, h, c = enc["memory"], enc["mask"], st["h"], st["c"]
        ctx_pre, st["cov_pre"], pen_pre = self.pre(h[-1], mem, st["kp_pre"], mask, st["cov_pre"])
        x = torch.cat([self.drop(self.emb(inp)), ctx_pre], dim=-1)
        for l, cell in enumerate(self.cells):
            h[l], c[l] = cell(x, (h[l], c[l]))
            x = self.drop(h[l]) if l < self.layers - 1 else h[l]
        ctx_post, st["cov_post"], pen_post = self.post(h[-1], mem, st["kp_post"], mask, st["cov_post"])
        logit = self.out(torch.cat([h[-1], ctx_post], dim=-1))
        pens = [p for p in (pen_pre, pen_post) if p is not None]
        return logit, (sum(pens) if pens else None)

    def forward(self, tin, enc, tgt_len, tf_ratio=1.0):
        """teacher forcing. tin (B,L) = BOS + ids | tgt_len (B,) = real targets incl. EOS -> logits (B,L,V), coverage penalty | None"""
        st, logits, pen_sum, inp = self.init_state(enc), [], None, tin[:, 0]
        for t in range(tin.size(1)):
            if t > 0:                                                  # tf_ratio < 1 -> scheduled sampling (feed own prediction)
                inp = tin[:, t] if (tf_ratio >= 1.0 or random.random() < tf_ratio) else logit.detach().argmax(-1)
            logit, pen = self.step(inp, st, enc)
            logits.append(logit)
            if pen is not None:
                term = (pen * (t < tgt_len).float()).sum()
                pen_sum = term if pen_sum is None else pen_sum + term
        cov_pen = None if pen_sum is None else pen_sum / tgt_len.sum().clamp(min=1)
        return torch.stack(logits, dim=1), cov_pen

    @torch.no_grad()
    def greedy(self, enc, bos, eos, max_len):
        """greedy decoding -> list of token-id lists (cut at EOS)."""
        mem = enc["memory"]
        st, inp = self.init_state(enc), torch.full((mem.size(0),), bos, dtype=torch.long, device=mem.device)
        outs, done = [], torch.zeros(mem.size(0), dtype=torch.bool, device=mem.device)
        for _ in range(max_len):
            logit, _ = self.step(inp, st, enc)
            inp = logit.argmax(-1)
            outs.append(inp)
            done |= inp == eos
            if bool(done.all()):
                break
        return [r[:r.index(eos)] if eos in r else r for r in torch.stack(outs, 1).tolist()]

#### SHARED (verbatim from contrastive_prelim.py): Stage 8 losses ####
def token_nce(v, vmask, t, tmask, tau):
    """token-level InfoNCE. v (B,T,dc) frame embeddings, vmask (B,T) bool, t (B,L,dc) token embeddings, tmask (B,L) float.
    score(token, video) = max over the video's frames of cos(token, frame); the token must pick ITS video among the B videos."""
    B, L, _ = t.shape
    sim = torch.einsum("ild,jtd->iljt", t, v).masked_fill(~vmask[None, None], -1e4)    # (B,L,B,T)
    logits = sim.amax(-1) / tau                                                        # (B,L,B)
    tgt = torch.arange(B, device=t.device)[:, None].expand(B, L)
    ce = F.cross_entropy(logits.reshape(B * L, B), tgt.reshape(-1), reduction="none").view(B, L)
    return (ce * tmask).sum() / tmask.sum().clamp(min=1)


def sentence_nce(v, t, tau):
    """symmetric (CLIP-style) InfoNCE between video embeddings v (B,dc) and sentence embeddings t (B,dc), both L2-normalised."""
    logits = v @ t.T / tau
    tgt = torch.arange(len(v), device=v.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))


def sentence_embeddings(model, enc, batch):
    """video = masked mean of the fused frame features; sentence = masked mean of the target-token embeddings."""
    tm = (torch.arange(batch["tout"].size(1), device=DEVICE)[None] < batch["ntok"][:, None]).float()      # (B,L) real tokens
    fm = enc["mask"].float()
    v = (enc["fused"].float() * fm[..., None]).sum(1) / fm.sum(1, keepdim=True).clamp(min=1)
    e = model.emb(batch["tout"])
    t = (e * tm[..., None]).sum(1) / tm.sum(1, keepdim=True).clamp(min=1)
    return F.normalize(model.v_sent(v), dim=-1), F.normalize(model.t_sent(t), dim=-1), tm
#### END SHARED ####

# ===== full model + loss =====
class SLTModel(nn.Module):
    """Stages 3-6 encoder (SLTEncoder) + Stage 7 decoder + Stage 8 projection heads."""
    def __init__(self, pre_kind, dec_kind, vocab, pad_id, d=D_MODEL, dc=D_C):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = SLTEncoder()
        self.decoder = AttnLSTMDecoder(vocab, pad_id, pre_kind, dec_kind)
        self.v_tok, self.t_tok = nn.Linear(d, dc), nn.Linear(d, dc)                  # token-level heads
        self.v_sent = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, dc))     # sentence-level heads
        self.t_sent = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, dc))

    @property
    def emb(self):                                                                   # decoder embedding table = text token embedding
        return self.decoder.emb


def compute_losses(model, batch, tf_ratio=1.0):
    """total = CE (label smoothing) + lambda_token * L_token + lambda_sentence * L_sentence [+ coverage penalty if used]."""
    enc = model.encoder(batch["feats"], batch["kp"], batch["lengths"])
    logits, cov_pen = model.decoder(batch["tin"], enc, batch["ntok"] + 1, tf_ratio)
    ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), batch["tout"].reshape(-1),
                         ignore_index=PAD, label_smoothing=LABEL_SMOOTHING)
    with torch.autocast(device_type=DEVICE.type, enabled=False):                      # contrastive part in fp32
        v, t, tm = sentence_embeddings(model, enc, batch)
        l_sent = sentence_nce(v, t, TAU)
        vt = F.normalize(model.v_tok(enc["fused"].float()), dim=-1)
        tt = F.normalize(model.t_tok(model.emb(batch["tout"])), dim=-1)
        l_tok = token_nce(vt, enc["mask"], tt, tm, TAU)
    cov = ce.new_zeros(()) if cov_pen is None else cov_pen
    total = ce + LAMBDA_TOKEN * l_tok + LAMBDA_SENT * l_sent + COVERAGE_LOSS_W * cov
    return dict(total=total, ce=ce, tok=l_tok, sent=l_sent, cov=cov)

@torch.no_grad()
def evaluate(model, loader):
    import sacrebleu
    model.eval()
    nll, ntok, Vs, Ts, hyps, refs = 0.0, 0, [], [], [], []
    for raw in loader:
        b = prepare_batch(raw)
        enc = model.encoder(b["feats"], b["kp"], b["lengths"])                  # fp32 on purpose
        logits, _ = model.decoder(b["tin"], enc, b["ntok"] + 1)
        nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), b["tout"].reshape(-1), ignore_index=PAD, reduction="sum"))
        ntok += int((b["tout"] != PAD).sum())
        v, t, _ = sentence_embeddings(model, enc, b)
        Vs.append(v.float()); Ts.append(t.float())
        hyps += [TOKENIZER.decode(h) for h in model.decoder.greedy(enc, BOS, EOS, MAX_TGT)]
        refs += b["texts"]
    v, t = torch.cat(Vs), torch.cat(Ts)
    sim, ar = v @ t.T, torch.arange(len(v), device=v.device)
    bleu = sacrebleu.corpus_bleu(hyps, [refs], lowercase=True)
    n = len(hyps)
    model.train()
    return dict(val_ce=nll / ntok, val_ppl=math.exp(min(nll / ntok, 20)), val_bleu4=float(bleu.score),
                bleu_p1=float(bleu.precisions[0]), bleu_p2=float(bleu.precisions[1]), bleu_p3=float(bleu.precisions[2]),
                bleu_p4=float(bleu.precisions[3]), r1_v2t=float((sim.argmax(1) == ar).float().mean()),
                r1_t2v=float((sim.argmax(0) == ar).float().mean()),
                samples=[(hyps[i], refs[i]) for i in (0, n // 2, n - 1)])

def train_one_epoch(model, opt, sched, scaler, epoch, show_eta=False):
    model.train()
    train_sampler.set_epoch(epoch)
    sums, n, skipped, t0 = np.zeros(4), 0, 0, time.time()
    pbar = tqdm(train_loader, total=len(train_sampler), desc=f"epoch {epoch + 1}", leave=False)
    for step, raw in enumerate(pbar):
        batch = prepare_batch(raw)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            out = compute_losses(model, batch, TF_RATIO)
        if not torch.isfinite(out["total"]):                                   # fp16 overflow / bad batch: skip it, keep training
            skipped += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        scaler.scale(out["total"]).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        vals = np.array([float(out[k]) for k in ("ce", "tok", "sent", "cov")])
        sums += vals; n += 1
        if step % 20 == 0:
            pbar.set_postfix(ce=f"{vals[0]:.2f}", tok=f"{vals[1]:.2f}", sent=f"{vals[2]:.2f}")
        if show_eta and step == 50:
            per = (time.time() - t0) / 51
            print(f"  speed: {per:.2f} s/step -> ~{per * len(train_sampler) / 60:.0f} min per epoch (+ validation), "
                  f">= {MIN_EPOCHS} epochs ~ {per * len(train_sampler) * MIN_EPOCHS / 3600:.1f} h")
    m = sums / max(n, 1)
    return dict(train_ce=m[0], train_tok=m[1], train_sent=m[2], train_cov=m[3], skipped=skipped, train_min=(time.time() - t0) / 60)


def save_ckpt(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


CONFIG_KEYS = ["MAX_FRAMES", "MAX_TGT", "BATCH_SIZE", "BUCKET_BY_LENGTH", "D_MODEL", "LSTM_LAYERS", "DROPOUT", "TOK_VOCAB", "HEADS", "D_ATT",
               "ATTN_DROPOUT", "COVERAGE_LOSS_W", "TF_RATIO", "LAMBDA_TOKEN", "LAMBDA_SENT", "TAU", "D_C", "LR", "WEIGHT_DECAY", "CLIP",
               "LABEL_SMOOTHING", "MIN_EPOCHS", "MAX_EPOCHS", "PATIENCE", "WARMUP_STEPS", "MIN_LR_RATIO", "SEED"]

def run_experiment(exp_id):
    pre, dec = EXPERIMENTS[exp_id]
    name = f"exp{exp_id}_{pre}_{dec}"
    out = EXP_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 100}\nExperiment {exp_id}: pre-decoder attention = {pre} | decoder attention = {dec}   -> {out}\n{'=' * 100}")
    set_seed(SEED)
    model = SLTModel(pre, dec, TOKENIZER.vocab_size, PAD).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = MAX_EPOCHS * len(train_sampler)

    def lr_lambda(s):                                                          # linear warm-up, then cosine decay to MIN_LR_RATIO
        if s < WARMUP_STEPS:
            return (s + 1) / WARMUP_STEPS
        p = min(1.0, (s - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS))
        return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    st = dict(epoch=0, best_bleu=-1.0, best_ce=1e9, best_epoch=0, bad=0, history=[], minutes=0.0, done=False)
    resumed = False
    if RESUME and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); st = ck["state"]; resumed = True
        print(f"resumed after epoch {st['epoch']} (best BLEU-4 {st['best_bleu']:.2f} at epoch {st['best_epoch']})")
    cfg = {k: globals()[k] for k in CONFIG_KEYS}
    (out / "config.json").write_text(json.dumps(dict(exp=exp_id, pre_decoder=pre, decoder=dec, params=n_params, **cfg), indent=2))
    print(f"parameters: {n_params / 1e6:.2f} M | steps/epoch {len(train_sampler)} | schedule {MAX_EPOCHS} epochs")

    while not st["done"] and st["epoch"] < MAX_EPOCHS:
        ep = st["epoch"] + 1
        tr = train_one_epoch(model, opt, sched, scaler, st["epoch"], show_eta=not resumed and ep == 1)
        t_ev = time.time()
        ev = evaluate(model, val_loader)
        row = dict(epoch=ep, **tr, **{k: v for k, v in ev.items() if k != "samples"}, lr=opt.param_groups[0]["lr"],
                   eval_min=(time.time() - t_ev) / 60)
        st["history"].append(row)
        st["minutes"] += row["train_min"] + row["eval_min"]
        better = ev["val_bleu4"] > st["best_bleu"] or (ev["val_bleu4"] == st["best_bleu"] and ev["val_ce"] < st["best_ce"])
        if better:
            st.update(best_bleu=ev["val_bleu4"], best_ce=ev["val_ce"], best_epoch=ep, bad=0)
            save_ckpt(out / "best.pt", dict(model=model.state_dict(), epoch=ep, val=ev, exp=exp_id, pre=pre, dec=dec))
        else:
            st["bad"] += 1
        st["epoch"] = ep
        if ep >= MIN_EPOCHS and st["bad"] >= PATIENCE:
            st["done"] = True
        save_ckpt(out / "last.pt", dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                        scaler=scaler.state_dict(), state=st))
        pd.DataFrame(st["history"]).to_csv(out / "history.csv", index=False)
        print(f"epoch {ep:2d} | train ce {tr['train_ce']:.3f} tok {tr['train_tok']:.3f} sent {tr['train_sent']:.3f}"
              f"{' cov %.3f' % tr['train_cov'] if tr['train_cov'] else ''} | val ce {ev['val_ce']:.3f} ppl {ev['val_ppl']:.1f} "
              f"BLEU-4 {ev['val_bleu4']:.2f} | R@1 {ev['r1_v2t']:.3f}/{ev['r1_t2v']:.3f} | skipped {tr['skipped']} | "
              f"{row['train_min'] + row['eval_min']:.1f} min{'  *best*' if better else ''}")
        for hyp, ref in ev["samples"][:2]:
            print(f"     hyp: {hyp[:110]}\n     ref: {ref[:110]}")
        assert math.isfinite(ev["val_ce"]), "validation is NaN: stop and check"
        if st["done"]:
            print(f"early stopping: no BLEU-4 improvement for {PATIENCE} epochs (and epoch >= {MIN_EPOCHS})")

    summary = dict(exp=exp_id, pre_decoder=pre, decoder=dec, epochs_run=st["epoch"], best_epoch=st["best_epoch"],
                   best_val_bleu4=st["best_bleu"], val_ce_at_best=st["best_ce"], params_M=round(n_params / 1e6, 2),
                   hours=round(st["minutes"] / 60, 2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    del model, opt, sched, scaler
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return summary

def smoke_test(exp_id, n_steps=4):
    pre, dec = EXPERIMENTS[exp_id]
    print(f"\n--- smoke test exp {exp_id}: {pre} / {dec}")
    set_seed(SEED)
    model = SLTModel(pre, dec, TOKENIZER.vocab_size, PAD).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    train_sampler.set_epoch(0)
    model.train()
    times = []
    for s, raw in zip(range(n_steps), train_loader):
        batch = prepare_batch(raw)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            out = compute_losses(model, batch, TF_RATIO)
        assert torch.isfinite(out["total"]), f"non-finite loss {out}"
        scaler.scale(out["total"]).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        print(f"  step {s}: batch {tuple(batch['kp'].shape[:2])} tgt {tuple(batch['tout'].shape)} | " +
              " ".join(f"{k} {float(v):.3f}" for k, v in out.items()) + f" | {times[-1]:.2f}s")
    model.eval()
    with torch.no_grad():
        enc = model.encoder(batch["feats"], batch["kp"], batch["lengths"])
        logits, _ = model.decoder(batch["tin"], enc, batch["ntok"] + 1)
        hyp = model.decoder.greedy(enc, BOS, EOS, MAX_TGT)
    assert logits.shape == (*batch["tout"].shape, TOKENIZER.vocab_size)
    assert torch.isfinite(logits).all(), "NaN/inf in fp32 validation logits"
    print(f"  fp32 eval OK | logits {tuple(logits.shape)} | greedy decoded {len(hyp)} sentences, first has {len(hyp[0])} tokens")
    per = float(np.median(times[1:])) if len(times) > 1 else times[0]
    print(f"  ~{per:.2f} s/step -> ~{per * len(train_sampler) / 60:.0f} min per epoch -> {MIN_EPOCHS} epochs ~ {per * len(train_sampler) * MIN_EPOCHS / 3600:.1f} h (+ validation)")
    del model, opt, scaler
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


import sacrebleu                                                                # fail early if it is not installed
for eid in RUN_EXPERIMENTS:
    smoke_test(eid)

results = []
for eid in RUN_EXPERIMENTS:
    results.append(run_experiment(eid))
summary_df = pd.DataFrame(results)
summary_df.to_csv(EXP_DIR / ("summary_exp_" + "_".join(map(str, RUN_EXPERIMENTS)) + ".csv"), index=False)
print("\n", summary_df.to_string(index=False))

# ======================= REPORT: loss plots | GFLOPs (train / val / test / total) | sample predictions =======================
# Paste at the END of the notebook (after the training cell). Identical in all three notebooks: it uses RUN_EXPERIMENTS.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.utils.rnn import pack_padded_sequence
import sacrebleu

TEST_CSV          = ROOT / "how2sign_test.csv"   # <-- CONFIRM the file name (tab separated, same format as train/val). Needs test_kp65_clean\ and stage_outputs\test\stage3_cnn512\
REPORT_DIR        = EXP_DIR / "report"           # everything below is saved here
FLOPS_MAX_BATCHES = None                         # None = every batch of every split (exact). e.g. 100 = measure 100 length-spread batches per split and scale up (faster)
N_SAMPLES         = 8                            # sample predictions per split
SAMPLE_SPLITS     = ["val", "test"]              # add "train" if wanted
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def exp_dir(eid):
    pre, dec = EXPERIMENTS[eid]
    return EXP_DIR / f"exp{eid}_{pre}_{dec}"


# ---------------------------------------------------------------- splits (train/val already built above, test built here)
SPLITS = {"train": (train_ds, train_len), "val": (val_ds, val_len)}
try:
    SPLITS["test"] = build_split("test", TEST_CSV)
except Exception as e:
    print("!! test split not available -> test GFLOPs / test samples are skipped:", repr(e)[:250])


# ================================================================ 1) LOSS PLOTS: train vs val
def plot_losses(eids):
    hist = {}
    for eid in eids:
        p = exp_dir(eid) / "history.csv"
        if not p.exists():
            print(f"!! exp {eid}: {p} not found (train first)"); continue
        h = pd.read_csv(p); hist[eid] = h
        best = int(h.loc[h["val_bleu4"].idxmax(), "epoch"])
        fig, ax = plt.subplots(1, 3, figsize=(17, 4))
        ax[0].plot(h.epoch, h.train_ce, label="train CE (label smoothing 0.1, dropout on)")
        ax[0].plot(h.epoch, h.val_ce, label="val CE (plain token NLL)")
        ax[0].axvline(best, ls="--", c="grey", label=f"best epoch {best} (val BLEU-4)")
        ax[0].set(title="Cross-entropy: train vs val", xlabel="epoch", ylabel="loss"); ax[0].legend(fontsize=8)
        ax[1].plot(h.epoch, h.train_tok, label="token-level InfoNCE (train)")
        ax[1].plot(h.epoch, h.train_sent, label="sentence-level InfoNCE (train)")
        ax[1].set(title="Contrastive losses (train)", xlabel="epoch", ylabel="loss"); ax[1].legend(fontsize=8)
        ax[2].plot(h.epoch, h.val_bleu4, c="tab:green")
        ax[2].axvline(best, ls="--", c="grey")
        ax[2].set(title="Validation BLEU-4 (greedy)", xlabel="epoch", ylabel="BLEU-4")
        pre, dec = EXPERIMENTS[eid]
        fig.suptitle(f"Exp {eid}: pre-decoder = {pre} | decoder = {dec}")
        fig.tight_layout(); fig.savefig(REPORT_DIR / f"loss_exp{eid}.png", dpi=150); plt.show()
    if len(hist) > 1:                                            # overlay of the experiments of this notebook
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for i, (eid, h) in enumerate(hist.items()):
            c = f"C{i}"
            ax.plot(h.epoch, h.train_ce, "--", c=c, label=f"exp {eid} train")
            ax.plot(h.epoch, h.val_ce, "-", c=c, label=f"exp {eid} val")
        ax.set(title="Train (dashed) vs val (solid) cross-entropy", xlabel="epoch", ylabel="loss"); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(REPORT_DIR / ("loss_overlay_" + "_".join(map(str, hist)) + ".png"), dpi=150); plt.show()
    return hist


histories = plot_losses(RUN_EXPERIMENTS)


# ================================================================ 2) GFLOPs
# torch FlopCounterMode: counts matmul / conv / bmm / attention ops, 1 multiply-add = 2 FLOPs. GFLOPs = FLOPs / 1e9.
#   train split : forward + backward of the training loss (CE + contrastive [+ coverage]) = ONE training epoch's worth of compute
#   val / test  : what evaluate() does = encoder + teacher-forced decoder + greedy decoding (fp32)
#   total       : train + val + test, one pass each
def _probe(make, run):
    try:
        m = make().to(DEVICE)
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                run(m)
        return fc.get_total_flops() > 0
    except Exception as e:
        print("   probe failed:", repr(e)[:120]); return False


def _run_packed_lstm(m):
    x = torch.randn(2, 5, 8, device=DEVICE)
    m(pack_padded_sequence(x, torch.tensor([5, 3]), batch_first=True, enforce_sorted=False))


LSTM_ENC_COUNTED  = _probe(lambda: nn.LSTM(8, 8, 1, batch_first=True), _run_packed_lstm)
LSTM_CELL_COUNTED = _probe(lambda: nn.LSTMCell(8, 8), lambda m: m(torch.randn(2, 8, device=DEVICE)))
print(f"FLOP counter sees nn.LSTM (encoder): {LSTM_ENC_COUNTED} | nn.LSTMCell (decoder): {LSTM_CELL_COUNTED}")
if not LSTM_ENC_COUNTED:
    print("   -> encoder LSTM FLOPs (cuDNN kernels are invisible to the counter) are added analytically: 2*4*H*(d_in+H) per real frame per layer")
if not LSTM_CELL_COUNTED:
    print("   !! decoder LSTMCell FLOPs are NOT counted on this device/torch version -> GFLOPs are a slight under-estimate")


def enc_lstm_flops(lengths):
    H = D_MODEL
    per_frame = sum(2 * 4 * H * ((D_MODEL if l == 0 else H) + H) for l in range(LSTM_LAYERS))
    return per_frame * int(lengths.sum())


def count_split(model, name, train):
    ds, lens = SPLITS[name]
    bs = BATCH_SIZE if train else EVAL_BS
    batches = sorted_batches(lens, bs)
    if FLOPS_MAX_BATCHES is not None and FLOPS_MAX_BATCHES < len(batches):              # length-spread subset, scaled up afterwards
        batches = [batches[i] for i in np.unique(np.linspace(0, len(batches) - 1, FLOPS_MAX_BATCHES).astype(int))]
    loader = DataLoader(ds, batch_sampler=batches, **loader_kw)
    model.train(train)
    total, n_done = 0.0, 0
    for raw in tqdm(loader, total=len(batches), desc=f"GFLOPs {name}", leave=False):
        b = prepare_batch(raw)
        extra = 0 if LSTM_ENC_COUNTED else enc_lstm_flops(b["lengths"])
        with FlopCounterMode(display=False) as fc:
            if train:                                                                    # forward + backward (checkpoint recompute included)
                with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                    out = compute_losses(model, b, TF_RATIO)
                out["total"].backward()
                model.zero_grad(set_to_none=True)
                extra *= 3                                                               # backward ~ 2x forward
            else:
                with torch.no_grad():
                    enc = model.encoder(b["feats"], b["kp"], b["lengths"])
                    model.decoder(b["tin"], enc, b["ntok"] + 1)
                    model.decoder.greedy(enc, BOS, EOS, MAX_TGT)
        total += fc.get_total_flops() + extra
        n_done += len(b["texts"])
    return total * (len(ds) / max(n_done, 1)) / 1e9, len(ds)


def load_model(eid):
    pre, dec = EXPERIMENTS[eid]
    model = SLTModel(pre, dec, TOKENIZER.vocab_size, PAD).to(DEVICE)
    p = exp_dir(eid) / "best.pt"
    if p.exists():
        ck = torch.load(p, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); tag = f"best.pt (epoch {ck['epoch']})"
    else:
        tag = "UNTRAINED weights (best.pt not found)"
    return model, tag


# ================================================================ 3) SAMPLE PREDICTIONS (greedy decoding)
def sample_predictions(model, split, eid):
    ds, _ = SPLITS[split]
    idx = sorted(np.random.RandomState(SEED).choice(len(ds), min(N_SAMPLES, len(ds)), replace=False).tolist())
    b = prepare_batch(collate_fn([ds[i] for i in idx]))
    model.eval()
    with torch.no_grad():
        enc = model.encoder(b["feats"], b["kp"], b["lengths"])
        hyps = [TOKENIZER.decode(h) for h in model.decoder.greedy(enc, BOS, EOS, MAX_TGT)]
    rows = []
    for i, hyp, ref in zip(idx, hyps, b["texts"]):
        rows.append(dict(exp=eid, split=split, clip=ds.files[i].stem, reference=ref, prediction=hyp,
                         sentence_bleu=round(sacrebleu.sentence_bleu(hyp, [ref], lowercase=True).score, 1)))
    return rows


# ================================================================ run for every experiment of this notebook
flops_rows, sample_rows = [], []
for eid in RUN_EXPERIMENTS:
    pre, dec = EXPERIMENTS[eid]
    model, tag = load_model(eid)
    print(f"\n{'=' * 90}\nExp {eid} ({pre} / {dec}) | weights: {tag}\n{'=' * 90}")
    n_params = sum(p.numel() for p in model.parameters())
    row = dict(exp=eid, pre_decoder=pre, decoder=dec, params_M=round(n_params / 1e6, 2))
    for name in ("train", "val", "test"):
        if name in SPLITS:
            g, n = count_split(model, name, train=(name == "train"))
            row[f"{name}_clips"], row[f"{name}_GFLOPs"] = n, round(g, 1)
    row["total_GFLOPs"] = round(sum(row.get(f"{s}_GFLOPs", 0.0) for s in ("train", "val", "test")), 1)
    sj = exp_dir(eid) / "summary.json"                                            # whole training run: epochs x (train + val) + one test pass
    if sj.exists():
        ep = json.loads(sj.read_text())["epochs_run"]
        row["epochs_run"] = ep
        row["full_run_GFLOPs"] = round(ep * (row["train_GFLOPs"] + row["val_GFLOPs"]) + row.get("test_GFLOPs", 0.0), 1)
    flops_rows.append(row)
    for split in SAMPLE_SPLITS:
        if split in SPLITS:
            sample_rows += sample_predictions(model, split, eid)
    del model; gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

flops_df = pd.DataFrame(flops_rows)
flops_df.to_csv(REPORT_DIR / ("gflops_exp_" + "_".join(map(str, RUN_EXPERIMENTS)) + ".csv"), index=False)
samples_df = pd.DataFrame(sample_rows)
samples_df.to_csv(REPORT_DIR / ("sample_predictions_exp_" + "_".join(map(str, RUN_EXPERIMENTS)) + ".csv"), index=False)

print("\n" + "#" * 90 + "\nGFLOPs (train = fwd+bwd of one epoch | val/test = encoder + teacher-forced decoder + greedy | total = train+val+test)\n" + "#" * 90)
print(flops_df.to_string(index=False))
for (eid, split), g in samples_df.groupby(["exp", "split"]):
    print(f"\n--- sample predictions | exp {eid} | {split} ---")
    for r in g.itertuples():
        print(f"[{r.clip}] sentence-BLEU {r.sentence_bleu}\n   REF: {r.reference}\n   HYP: {r.prediction}")
print(f"\nsaved to {REPORT_DIR}")

