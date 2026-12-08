r"""
================================================================================
 MODEL 1 - GRU Seq2Seq + Attention (Baseline)            [LOCAL / LAPTOP VERSION]
 Side-view Sign Language Translation on How2Sign
================================================================================

Runs on your own machine (no Kaggle).  Place this file in EITHER of these:

    Assignment 2\Model 1\train_model1.py      (Data is found one level up)
    Assignment 2\train_model1.py              (Data is found next to it)

The script looks for a  Data  folder next to itself, then one level up, so with
Assignment 2 it just works.  If your Data lives somewhere else, pass --data-dir.

    Assignment 2\
        Data\
            Keypoint Extraction\
                frame_counts\frame_counts_{train,val,test}.csv
                train_keypoints\*.npz   val_keypoints\*.npz   test_keypoints\*.npz
            Translations\how2sign_{train,val,test}.csv

This file does NOT need Model_2.py or run_model2_demo.py - it is self-contained.

Setup (once):
    pip install torch pandas matplotlib sacrebleu rouge-score

NO clip is dropped and NO frame is truncated: every clip with a .npz is used at full length
(long clips go into smaller batches - see --max-batch-frames).

Usage (from the folder containing this file):
    python train_model1.py                       # ALL train/val/test clips, 50 epochs
    python train_model1.py --epochs 2 --train-size 64 --val-size 32 --test-size 32   # smoke test
    python train_model1.py --batch-size 16       # if you run out of memory
    python train_model1.py --workers 2           # faster data loading on Windows
    python train_model1.py --no-resume           # ignore an existing checkpoint
    python train_model1.py --data-dir "C:\path\to\Data"   # only if Data is elsewhere

Outputs are written to  outputs_model1\  next to this file:
    model1_metrics_train_val_test.csv   (BLEU-1..4, ROUGE-L, Loss)
    plot_A_loss_curve.png  plot_B_lr_schedule.png  plot_C_val_bleu4.png
    model1_sample_test_translations.txt
    model1_gflops_report.txt
    model1_checkpoint.pt   resumable checkpoint, updated every epoch
    model1_best.pt         best weights (by val BLEU-4)
    model1_final.pkl       final model + vocab + config

CHECKPOINT / RESUME: if model1_checkpoint.pt exists in the output folder, training
resumes from it automatically (epoch, optimizer, LR scheduler, best BLEU, early-stop
counter).  Use --no-resume (or delete the file) to start from scratch.
================================================================================
"""

import os
import re
import sys
import copy
import time
import random
import pickle
import argparse
from functools import partial
from dataclasses import dataclass, asdict
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")          # save plots to files, never open a window
import matplotlib.pyplot as plt

try:
    import sacrebleu
    from rouge_score import rouge_scorer
except ImportError:
    os.system(f'"{sys.executable}" -m pip install -q sacrebleu rouge-score')
    import sacrebleu
    from rouge_score import rouge_scorer


# ==============================================================================
# LOCAL PATHS (relative to this file)
# ==============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))


def resolve_data_dir(user_arg=None):
    """--data-dir if given, else  <here>/Data, else  <here>/../Data."""
    candidates = [user_arg] if user_arg else [os.path.join(HERE, "Data"),
                                              os.path.join(HERE, "..", "Data")]
    for c in candidates:
        if c and os.path.isdir(os.path.join(c, "Keypoint Extraction")):
            return os.path.abspath(c)
    sys.exit("Could not find the Data folder (expected a 'Keypoint Extraction' folder inside it).\n"
             "Looked in:\n  " + "\n  ".join(os.path.abspath(c) for c in candidates if c) +
             "\nPass its location with --data-dir.")


def set_data_paths(data_dir):
    global DATA_DIR, KP_ROOT, FC_DIR, TR_DIR
    DATA_DIR = data_dir
    KP_ROOT = os.path.join(DATA_DIR, "Keypoint Extraction")
    FC_DIR = os.path.join(KP_ROOT, "frame_counts")
    TR_DIR = os.path.join(DATA_DIR, "Translations")


DATA_DIR = KP_ROOT = FC_DIR = TR_DIR = None   # filled in by set_data_paths() in main()


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

@dataclass
class Config:
    input_points: int = 75          # pose(33) + hand_left(21) + hand_right(21) = 75 BFH points
    coord_dim: int = 3
    use_face: bool = False
    max_src_len: int = 0          # 0 = NEVER truncate frames
    max_tgt_len: int = 60
    vocab_size: int = 5000

    embed_dim: int = 512
    enc_hidden: int = 1000
    enc_layers: int = 2             # reduced from 4 -> faster training, similar quality
    dec_hidden: int = 1000
    dec_layers: int = 2             # reduced from 4 -> faster training, similar quality
    dec_embed_dim: int = 512
    attn_dim: int = 1000
    dropout: float = 0.3

    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    lr: float = 3e-4
    lr_factor: float = 0.5
    lr_patience: int = 3
    weight_decay: float = 1e-5
    grad_clip_norm: float = 5.0
    label_smoothing: float = 0.1

    batch_size: int = 32
    max_epochs: int = 50            # Minimum 50 epochs per lab assignment guidelines
    early_stop_patience: int = 10

    beam_width: int = 5
    seed: int = 42


# ==============================================================================
# 2. VOCABULARY & TOKENIZER
# ==============================================================================

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"


def tokenize(sentence: str):
    if not isinstance(sentence, str) or pd.isna(sentence):
        return []
    sentence = sentence.strip().lower()
    sentence = re.sub(r"([.,!?;:])", r" \1 ", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    return sentence.split(" ") if sentence else []


class Vocab:
    def __init__(self, sentences, max_size=5000, min_freq=1):
        counter = Counter()
        for s in sentences:
            counter.update(tokenize(s))
        specials = [PAD, SOS, EOS, UNK]
        most_common = [w for w, c in counter.most_common(max_size - len(specials)) if c >= min_freq]
        self.itos = specials + most_common
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, sentence, add_sos_eos=True, max_len=None):
        ids = [self.stoi.get(t, self.stoi[UNK]) for t in tokenize(sentence)]
        if max_len is not None:
            ids = ids[: max_len - (2 if add_sos_eos else 0)]
        if add_sos_eos:
            ids = [self.stoi[SOS]] + ids + [self.stoi[EOS]]
        return ids

    def decode(self, ids, strip_special=True):
        words = []
        for i in ids:
            if isinstance(i, torch.Tensor):
                i = i.item()
            w = self.itos[i] if (0 <= i < len(self.itos)) else UNK
            if strip_special and w in (PAD, SOS, EOS):
                if w == EOS:
                    break
                continue
            words.append(w)
        return " ".join(words)

    @property
    def pad_id(self): return self.stoi[PAD]

    @property
    def sos_id(self): return self.stoi[SOS]

    @property
    def eos_id(self): return self.stoi[EOS]

    @property
    def unk_id(self): return self.stoi[UNK]


# ==============================================================================
# 3. LOCAL DATA ACCESS (translations CSV x frame_counts CSV x .npz files on disk)
# ==============================================================================

def join_key(name: str) -> str:
    """'-abc_0-5-rgb_side.mp4' / '-abc_0-5-rgb_front' -> '-abc_0-5'"""
    if not isinstance(name, str):
        return ""
    base = os.path.splitext(name)[0] if name.lower().endswith((".mp4", ".npz")) else name
    return base.split("-rgb_")[0]


def index_npz_files(split: str) -> dict:
    """stem -> full path for every .npz under <split>_keypoints (handles nested folders)."""
    root = os.path.join(KP_ROOT, f"{split}_keypoints")
    files = {}
    for dirpath, _, names in os.walk(root):
        for n in names:
            if n.endswith(".npz"):
                files[os.path.splitext(n)[0]] = os.path.join(dirpath, n)
    return files


def _npz_frames(path: str) -> int:
    with np.load(path) as d:
        return int(d["pose"].shape[0])


def build_split_index(split: str, subset_size: int = 0, seed: int = 42, min_frames: int = 0) -> pd.DataFrame:
    """
    Every translation row that has a keypoint .npz on disk is used - nothing is dropped for
    being short/long or missing from frame_counts (lengths are then read from the .npz).
    min_frames=0 keeps everything; subset_size=0 -> ALL clips.  A clip can only be skipped
    if it truly has no .npz file (there is nothing to feed the model).
    """
    t_path = os.path.join(TR_DIR, f"how2sign_{split}.csv")
    f_path = os.path.join(FC_DIR, f"frame_counts_{split}.csv")
    if not os.path.exists(t_path):
        sys.exit(f"[{split}] missing file: {t_path}")
    files = index_npz_files(split)
    if not files:
        sys.exit(f"[{split}] no .npz files found in {os.path.join(KP_ROOT, split + '_keypoints')}")

    t = pd.read_csv(t_path, sep="\t")
    t["key"] = t["SENTENCE_NAME"].apply(join_key)
    t = t.drop_duplicates("key").copy()
    t["SENTENCE"] = t["SENTENCE"].fillna("").astype(str)
    n_rows = len(t)

    key2stem = {join_key(stem): stem for stem in files}
    t["clip_name"] = t["key"].map(key2stem)
    df = t.dropna(subset=["clip_name"]).copy()
    df["path"] = df["clip_name"].map(files)

    lens = {}
    if os.path.exists(f_path):
        f = pd.read_csv(f_path)
        f["key"] = f["clip_name"].apply(join_key)
        lens = dict(zip(f["key"], f["sampled_frame_count"]))
    df["n_frames"] = df["key"].map(lens)
    miss = df["n_frames"].isna()
    if miss.any():
        print(f"[{split}] reading frame counts from {int(miss.sum())} .npz files (not in frame_counts csv) ...")
        df.loc[miss, "n_frames"] = df.loc[miss, "path"].apply(_npz_frames)
    df["n_frames"] = df["n_frames"].astype(int)
    if min_frames > 0:
        df = df[df["n_frames"] >= min_frames]

    print(f"[{split}] translation rows: {n_rows} | with .npz on disk (USED): {len(df)} | "
          f"rows without any .npz: {n_rows - int(t['clip_name'].notna().sum())} | "
          f"frames: min {int(df['n_frames'].min())}, max {int(df['n_frames'].max())} (no truncation)")
    if len(df) == 0:
        sys.exit(f"[{split}] no usable clips - check that file names match between the CSV and the .npz files.")
    if subset_size and len(df) > subset_size:
        df = df.sample(n=subset_size, random_state=seed)
    return df.reset_index(drop=True)


def _load_keypoint_file(path: str):
    """Loads one clip. Only the arrays Model 1 uses are read (the large face array is skipped)."""
    data = np.load(path)
    return {k: data[k] for k in ("pose", "hand_left", "hand_right") if k in data.files}


def normalize_pose(pose: np.ndarray, hand_left: np.ndarray = None, hand_right: np.ndarray = None) -> np.ndarray:
    T = pose.shape[0]
    if T == 0:
        return np.zeros((1, 75, 3), dtype=np.float32)

    if hand_left is None or hand_left.shape[0] == 0:
        hand_left = np.zeros((T, 21, 3), dtype=np.float32)
    if hand_right is None or hand_right.shape[0] == 0:
        hand_right = np.zeros((T, 21, 3), dtype=np.float32)

    l_sh, r_sh = pose[:, 11, :2], pose[:, 12, :2]
    center = (l_sh + r_sh) / 2.0
    scale = np.linalg.norm(l_sh - r_sh, axis=1, keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)

    def norm(arr):
        out = arr.copy()
        out[:, :, 0] -= center[:, 0:1]
        out[:, :, 1] -= center[:, 1:2]
        out[:, :, 0] /= scale
        out[:, :, 1] /= scale
        return out

    return np.concatenate([norm(pose), norm(hand_left), norm(hand_right)], axis=1)


class KeypointTranslationDataset(Dataset):
    def __init__(self, index_df: pd.DataFrame, vocab: Vocab, cfg: Config):
        self.df = index_df.reset_index(drop=True)
        self.vocab = vocab
        self.cfg = cfg

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            arrs = _load_keypoint_file(row["path"])
        except Exception as e:
            raise RuntimeError(f"failed to load {row['path']}: {e}") from e

        pose = arrs["pose"]
        T = pose.shape[0]
        hand_left = arrs.get("hand_left", np.zeros((T, 21, 3), dtype=np.float32))
        hand_right = arrs.get("hand_right", np.zeros((T, 21, 3), dtype=np.float32))

        feats = normalize_pose(pose, hand_left, hand_right)
        feats = feats.reshape(feats.shape[0], -1).astype(np.float32)
        if self.cfg.max_src_len:
            feats = feats[: self.cfg.max_src_len]
        if feats.shape[0] == 0:
            feats = np.zeros((1, self.cfg.input_points * self.cfg.coord_dim), dtype=np.float32)

        tgt_ids = self.vocab.encode(str(row["SENTENCE"]), add_sos_eos=True, max_len=self.cfg.max_tgt_len)
        return {
            "src": torch.from_numpy(feats),
            "src_len": feats.shape[0],
            "tgt": torch.tensor(tgt_ids, dtype=torch.long),
            "tgt_len": len(tgt_ids),
            "sentence": str(row["SENTENCE"]),
            "clip_name": row["clip_name"],
        }


def collate_fn(batch, pad_id: int):
    batch = sorted(batch, key=lambda x: x["src_len"], reverse=True)
    src_lens = torch.tensor([b["src_len"] for b in batch], dtype=torch.long)
    tgt_lens = torch.tensor([b["tgt_len"] for b in batch], dtype=torch.long)
    feat_dim = batch[0]["src"].shape[1]

    src_padded = torch.zeros(len(batch), max(src_lens.max().item(), 1), feat_dim, dtype=torch.float32)
    tgt_padded = torch.full((len(batch), max(tgt_lens.max().item(), 1)), pad_id, dtype=torch.long)
    for i, b in enumerate(batch):
        src_padded[i, : b["src_len"]] = b["src"]
        tgt_padded[i, : b["tgt_len"]] = b["tgt"]

    return {
        "src": src_padded, "src_len": src_lens,
        "tgt": tgt_padded, "tgt_len": tgt_lens,
        "sentences": [b["sentence"] for b in batch],
        "clip_names": [b["clip_name"] for b in batch],
    }


class LengthBucketBatchSampler:
    """
    Batches clips of similar length together and caps (longest clip x batch size) at
    `max_frames`, so NOTHING has to be truncated or dropped: long clips simply end up
    in smaller batches.  Train: shuffled pools + shuffled batch order (new every epoch).
    Eval: length-sorted (less padding, faster).
    """
    def __init__(self, lengths, batch_size, max_frames, shuffle, seed=0, pool_mult=50):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size, self.max_frames = int(batch_size), int(max_frames)
        self.shuffle, self.seed, self.pool_mult, self.epoch = shuffle, seed, pool_mult, 0
        self._n = len(self._make_batches(False))

    def _make_batches(self, shuffle):
        n = len(self.lengths)
        if shuffle:
            rng = np.random.RandomState(self.seed + self.epoch)
            order = rng.permutation(n)
            pool = self.batch_size * self.pool_mult
            chunks = [order[i:i + pool] for i in range(0, n, pool)]
        else:
            chunks = [np.arange(n)]
        batches = []
        for c in chunks:
            c = c[np.argsort(self.lengths[c], kind="stable")]       # ascending length
            cur = []
            for idx in c:
                L = max(int(self.lengths[idx]), 1)
                if cur and (len(cur) + 1 > self.batch_size or L * (len(cur) + 1) > self.max_frames):
                    batches.append(cur)
                    cur = []
                cur.append(int(idx))
            if cur:
                batches.append(cur)
        if shuffle:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def __iter__(self):
        batches = self._make_batches(self.shuffle)
        self._n = len(batches)
        self.epoch += 1
        return iter(batches)

    def __len__(self):
        return self._n



# Number of DataLoader worker processes / frame budget per batch; set from args in main().
NUM_WORKERS = 0
MAX_BATCH_FRAMES = 0


def make_loader(ds, batch_size, shuffle, pad_id, device):
    """Length-bucketed DataLoader (no truncation) with a picklable collate for Windows workers."""
    budget = MAX_BATCH_FRAMES or batch_size * 300
    sampler = LengthBucketBatchSampler(ds.df["n_frames"].values, batch_size, budget, shuffle)
    return DataLoader(ds, batch_sampler=sampler,
                      collate_fn=partial(collate_fn, pad_id=pad_id),
                      num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0,
                      pin_memory=torch.device(device).type == "cuda")


# ==============================================================================
# 4. MODEL ARCHITECTURE
# ==============================================================================

class Encoder(nn.Module):
    def __init__(self, input_dim, embed_dim, hidden, layers, dropout):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)
        self.gru = nn.GRU(
            embed_dim, hidden, num_layers=layers, bidirectional=True,
            batch_first=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.layers = layers
        self.hidden = hidden

    def forward(self, src, src_len):
        x = self.dropout(torch.relu(self.proj(src)))
        packed = nn.utils.rnn.pack_padded_sequence(x, src_len.cpu(), batch_first=True, enforce_sorted=True)
        packed_out, h_n = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        h_n = h_n.view(self.layers, 2, -1, self.hidden)
        h_n = torch.cat([h_n[:, 0], h_n[:, 1]], dim=-1)
        return outputs, h_n


class Attention(nn.Module):
    def __init__(self, enc_dim, dec_hidden, attn_dim):
        super().__init__()
        self.W_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_dec = nn.Linear(dec_hidden, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_hidden_top, enc_outputs, src_mask):
        energy = torch.tanh(self.W_dec(dec_hidden_top).unsqueeze(1) + self.W_enc(enc_outputs))
        scores = self.v(energy).squeeze(-1)
        scores = scores.masked_fill(~src_mask, -1e9)
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, enc_dim, hidden, layers, attn_dim, dropout, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.attention = Attention(enc_dim, hidden, attn_dim)
        self.gru = nn.GRU(embed_dim + enc_dim, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(hidden + enc_dim + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward_step(self, input_tok, hidden, enc_outputs, src_mask):
        embedded = self.dropout(self.embedding(input_tok))
        context, attn_w = self.attention(hidden[-1], enc_outputs, src_mask)
        gru_in = torch.cat([embedded, context.unsqueeze(1)], dim=-1)
        gru_out, hidden = self.gru(gru_in, hidden)
        logits = self.out(torch.cat([gru_out.squeeze(1), context, embedded.squeeze(1)], dim=-1))
        return logits, hidden, attn_w


class Seq2Seq(nn.Module):
    def __init__(self, cfg: Config, vocab: Vocab):
        super().__init__()
        self.cfg = cfg
        self.vocab = vocab
        input_dim = cfg.input_points * cfg.coord_dim
        enc_dim = cfg.enc_hidden * 2
        self.encoder = Encoder(input_dim, cfg.embed_dim, cfg.enc_hidden, cfg.enc_layers, cfg.dropout)
        self.bridge = nn.Linear(enc_dim, cfg.dec_hidden)
        self.decoder = Decoder(len(vocab), cfg.dec_embed_dim, enc_dim, cfg.dec_hidden,
                                cfg.dec_layers, cfg.attn_dim, cfg.dropout, vocab.pad_id)

    def init_decoder_hidden(self, enc_h):
        return torch.tanh(self.bridge(enc_h))

    @staticmethod
    def make_src_mask(src_len, max_len, device):
        idx = torch.arange(max_len, device=device).unsqueeze(0)
        return idx < src_len.unsqueeze(1).to(device)

    def forward(self, src, src_len, tgt, teacher_forcing_ratio=0.5):
        device = src.device
        enc_outputs, enc_h = self.encoder(src, src_len)
        dec_hidden = self.init_decoder_hidden(enc_h)
        src_mask = self.make_src_mask(src_len, enc_outputs.shape[1], device)

        B, T_tgt = tgt.shape
        vocab_size = len(self.vocab)
        logits_all = torch.zeros(B, T_tgt - 1, vocab_size, device=device)

        input_tok = tgt[:, 0:1]
        for t in range(1, T_tgt):
            logits, dec_hidden, _ = self.decoder.forward_step(input_tok, dec_hidden, enc_outputs, src_mask)
            logits_all[:, t - 1] = logits
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = logits.argmax(-1, keepdim=True)
            input_tok = tgt[:, t:t + 1] if teacher_force else top1
        return logits_all

    @torch.no_grad()
    def greedy_decode(self, src, src_len, max_len=60):
        device = src.device
        enc_outputs, enc_h = self.encoder(src, src_len)
        dec_hidden = self.init_decoder_hidden(enc_h)
        src_mask = self.make_src_mask(src_len, enc_outputs.shape[1], device)

        B = src.shape[0]
        input_tok = torch.full((B, 1), self.vocab.sos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        out_tokens = [[] for _ in range(B)]

        for _ in range(max_len):
            logits, dec_hidden, _ = self.decoder.forward_step(input_tok, dec_hidden, enc_outputs, src_mask)
            logits[:, self.vocab.pad_id] = -1e9
            logits[:, self.vocab.sos_id] = -1e9
            next_tok = logits.argmax(-1, keepdim=True)
            for i in range(B):
                if not finished[i]:
                    tok_id = next_tok[i, 0].item()
                    if tok_id == self.vocab.eos_id:
                        finished[i] = True
                    else:
                        out_tokens[i].append(tok_id)
            input_tok = next_tok
            if finished.all():
                break
        return [self.vocab.decode(toks, strip_special=True) for toks in out_tokens]

    @torch.no_grad()
    def beam_search(self, src, src_len, max_len=60, beam_width=5):
        device = src.device
        enc_outputs, enc_h = self.encoder(src, src_len)
        dec_hidden = self.init_decoder_hidden(enc_h)
        src_mask = self.make_src_mask(src_len, enc_outputs.shape[1], device)

        sos, eos, pad = self.vocab.sos_id, self.vocab.eos_id, self.vocab.pad_id
        beams = [(torch.tensor([[sos]], device=device), dec_hidden, 0.0, False)]
        completed = []

        for _ in range(max_len):
            new_beams = []
            for seq, hidden, score, done in beams:
                if done:
                    completed.append((seq, score))
                    continue
                logits, new_hidden, _ = self.decoder.forward_step(seq[:, -1:], hidden, enc_outputs, src_mask)
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
                log_probs[pad] = -1e9
                log_probs[sos] = -1e9
                topk_lp, topk_idx = log_probs.topk(beam_width)
                for lp, idx in zip(topk_lp.tolist(), topk_idx.tolist()):
                    new_seq = torch.cat([seq, torch.tensor([[idx]], device=device)], dim=1)
                    new_beams.append((new_seq, new_hidden, score + lp, idx == eos))
            if not new_beams:
                break
            new_beams.sort(key=lambda x: x[2] / (max(x[0].shape[1], 1) ** 0.7), reverse=True)
            beams = new_beams[:beam_width]
            if all(b[3] for b in beams):
                completed.extend([(b[0], b[2]) for b in beams])
                break

        completed = completed or [(b[0], b[2]) for b in beams]
        completed.sort(key=lambda x: x[1] / (max(x[0].shape[1], 1) ** 0.7), reverse=True)
        return completed[0][0].squeeze(0).tolist()

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


# ==============================================================================
# 5. EVALUATION METRICS (BLEU-1..4, ROUGE-L, Loss)
# ==============================================================================

_rouge_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def compute_corpus_bleu_rouge(hyps, refs):
    hyps_clean = [h if h.strip() else "<empty>" for h in hyps]
    bleu = {}
    for n in (1, 2, 3, 4):
        bleu[f"bleu{n}"] = sacrebleu.BLEU(max_ngram_order=n, effective_order=True).corpus_score(
            hyps_clean, [refs]
        ).score
    rouge_l = sum(_rouge_scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps_clean))
    rouge_l = rouge_l / max(len(refs), 1) * 100
    return {**bleu, "rougeL": rouge_l}


@torch.no_grad()
def evaluate_split(model: Seq2Seq, loader, device, pad_id=0, label_smoothing=0.1, use_beam=False, beam_width=5, max_len=60):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=label_smoothing)
    total_loss, n_tokens = 0.0, 0
    hyps, refs, clip_names = [], [], []

    for batch in loader:
        src, src_len, tgt = batch["src"].to(device), batch["src_len"], batch["tgt"].to(device)
        logits = model(src, src_len, tgt, teacher_forcing_ratio=1.0)
        loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
        ntok = (tgt[:, 1:] != pad_id).sum().item()
        total_loss += loss.item() * ntok
        n_tokens += ntok

        if use_beam:
            batch_hyps = [
                model.vocab.decode(model.beam_search(src[i:i + 1], src_len[i:i + 1],
                                                       max_len=max_len, beam_width=beam_width), strip_special=True)
                for i in range(src.shape[0])
            ]
        else:
            batch_hyps = model.greedy_decode(src, src_len, max_len=max_len)
        hyps.extend(batch_hyps)
        refs.extend(batch["sentences"])
        clip_names.extend(batch["clip_names"])

    metrics = compute_corpus_bleu_rouge(hyps, refs)
    metrics["loss"] = total_loss / max(n_tokens, 1)
    return metrics, list(zip(clip_names, refs, hyps))


# ==============================================================================
# 6. DIRECT KEYPOINT TEST INFERENCE
# ==============================================================================

def test_single_keypoint_file(model: Seq2Seq, keypoint_path: str, vocab: Vocab, cfg: Config, device, beam_width=5):
    if not os.path.exists(keypoint_path):
        raise FileNotFoundError(f"Keypoint file not found: {keypoint_path}")

    if keypoint_path.endswith(".npz"):
        data = np.load(keypoint_path)
        arrs = {k: data[k] for k in ("pose", "hand_left", "hand_right", "face") if k in data}
    else:
        obj = np.load(keypoint_path, allow_pickle=True)
        arrs = obj.item() if obj.dtype == object else {"pose": obj}

    pose = arrs.get("pose")
    if pose is None:
        raise ValueError(f"No 'pose' array found in keypoint file: {keypoint_path}")

    T = pose.shape[0]
    hand_left = arrs.get("hand_left", np.zeros((T, 21, 3), dtype=np.float32))
    hand_right = arrs.get("hand_right", np.zeros((T, 21, 3), dtype=np.float32))

    feats = normalize_pose(pose, hand_left, hand_right)
    feats = feats.reshape(feats.shape[0], -1).astype(np.float32)
    if cfg.max_src_len:
        feats = feats[: cfg.max_src_len]

    src = torch.from_numpy(feats).unsqueeze(0).to(device)
    src_len = torch.tensor([feats.shape[0]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        greedy_text = model.greedy_decode(src, src_len, max_len=cfg.max_tgt_len)[0]
        beam_ids = model.beam_search(src, src_len, max_len=cfg.max_tgt_len, beam_width=beam_width)
        beam_text = vocab.decode(beam_ids, strip_special=True)

    return {
        "keypoint_file": os.path.basename(keypoint_path),
        "frames": T,
        "greedy_translation": greedy_text,
        "beam_translation": beam_text,
    }


# ==============================================================================
# 7. TRAINING LOOP WITH LIVE BATCH METRICS + CHECKPOINTING
# ==============================================================================

def run_epoch_train(model, loader, optimizer, pad_id, grad_clip, device, epoch=1, max_epochs=100,
                     teacher_forcing_ratio=0.5, label_smoothing=0.1, log_interval=10):
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=label_smoothing)
    total_loss, n_tokens = 0.0, 0
    num_batches = len(loader)
    start_time = time.time()

    for batch_idx, batch in enumerate(loader, 1):
        src, src_len, tgt = batch["src"].to(device), batch["src_len"], batch["tgt"].to(device)
        optimizer.zero_grad()
        logits = model(src, src_len, tgt, teacher_forcing_ratio=teacher_forcing_ratio)
        loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        ntok = (tgt[:, 1:] != pad_id).sum().item()
        total_loss += loss.item() * ntok
        n_tokens += ntok

        if batch_idx % log_interval == 0 or batch_idx == num_batches:
            running_loss = total_loss / max(n_tokens, 1)
            elapsed = time.time() - start_time
            pct = min(100.0, 100.0 * batch_idx / num_batches)
            print(f"  [Epoch {epoch:03d}/{max_epochs:03d}] Batch {batch_idx:04d}/~{num_batches:04d} ({pct:5.1f}%) | "
                  f"Batch Loss: {loss.item():.4f} | Running Avg: {running_loss:.4f} | Elapsed: {elapsed:.1f}s",
                  end="\r", flush=True)

    print()
    return total_loss / max(n_tokens, 1)


@torch.no_grad()
def run_epoch_eval(model, loader, pad_id, device, label_smoothing=0.1, log_interval=20):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=label_smoothing)
    total_loss, n_tokens = 0.0, 0
    hyps, refs = [], []
    num_batches = len(loader)

    for batch_idx, batch in enumerate(loader, 1):
        src, src_len, tgt = batch["src"].to(device), batch["src_len"], batch["tgt"].to(device)
        logits = model(src, src_len, tgt, teacher_forcing_ratio=1.0)
        loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
        ntok = (tgt[:, 1:] != pad_id).sum().item()
        total_loss += loss.item() * ntok
        n_tokens += ntok
        hyps.extend(model.greedy_decode(src, src_len, max_len=tgt.shape[1]))
        refs.extend(batch["sentences"])

        if batch_idx % log_interval == 0 or batch_idx == num_batches:
            print(f"  [Validating] Batch {batch_idx:03d}/{num_batches:03d}...",
                  end="\r" if batch_idx < num_batches else "\n", flush=True)

    metrics = compute_corpus_bleu_rouge(hyps, refs)
    return total_loss / max(n_tokens, 1), metrics


def save_checkpoint(path, epoch, model, optimizer, scheduler, history, best_bleu4, best_epoch, patience_ctr, cfg):
    """Saves everything needed to exactly resume training after an interruption."""
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "history": history,
        "best_bleu4": best_bleu4,
        "best_epoch": best_epoch,
        "patience_ctr": patience_ctr,
        "cfg": asdict(cfg),
    }, path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    scheduler.load_state_dict(ckpt["scheduler_state"])
    return ckpt


def train_model(model, cfg: Config, train_ds, val_ds, vocab: Vocab, device, out_dir: str, resume: bool = True):
    train_loader = make_loader(train_ds, cfg.batch_size, True, vocab.pad_id, device)
    val_loader = make_loader(val_ds, cfg.batch_size, False, vocab.pad_id, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                  betas=(cfg.adam_beta1, cfg.adam_beta2), weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.lr_factor, patience=cfg.lr_patience)

    history = {"train_loss": [], "val_loss": [], "val_bleu4": [], "lr": []}
    best_bleu4, best_epoch, best_state, patience_ctr = -1.0, -1, None, 0
    start_epoch = 1

    ckpt_path = os.path.join(out_dir, "model1_checkpoint.pt")
    if resume and os.path.exists(ckpt_path):
        print(f"Found existing checkpoint at {ckpt_path} -- resuming training.")
        ckpt = load_checkpoint(ckpt_path, model, optimizer, scheduler, device)
        history = ckpt["history"]
        best_bleu4 = ckpt["best_bleu4"]
        best_epoch = ckpt["best_epoch"]
        patience_ctr = ckpt["patience_ctr"]
        start_epoch = ckpt["epoch"] + 1
        best_state = copy.deepcopy(model.state_dict())
        print(f"Resuming from epoch {start_epoch} | best BLEU-4 so far: {best_bleu4:.2f} (epoch {best_epoch})")

    print(f"\n--- Training Model 1 for max {cfg.max_epochs} epochs (Early stopping patience = {cfg.early_stop_patience}) ---")
    for epoch in range(start_epoch, cfg.max_epochs + 1):
        t0 = time.time()
        train_loss = run_epoch_train(model, train_loader, optimizer, vocab.pad_id, cfg.grad_clip_norm, device,
                                      epoch=epoch, max_epochs=cfg.max_epochs, label_smoothing=cfg.label_smoothing)
        val_loss, val_metrics = run_epoch_eval(model, val_loader, vocab.pad_id, device,
                                                label_smoothing=cfg.label_smoothing)
        val_bleu4 = val_metrics["bleu4"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_bleu4"].append(val_bleu4)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        scheduler.step(val_bleu4)

        improved = val_bleu4 > best_bleu4
        if improved:
            best_bleu4, best_epoch = val_bleu4, epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_ctr = 0
        else:
            patience_ctr += 1

        print(f"[Epoch {epoch:03d}/{cfg.max_epochs:03d} Done] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val BLEU-4: {val_bleu4:.2f} | LR: {optimizer.param_groups[0]['lr']:.2e} | "
              f"Epoch Time: {time.time() - t0:.1f}s{'  *best*' if improved else ''}")

        # Save a resumable checkpoint after every epoch, so an interrupted run
        # (Ctrl+C, power loss, etc.) can pick up right where it left off.
        save_checkpoint(ckpt_path, epoch, model, optimizer, scheduler, history,
                         best_bleu4, best_epoch, patience_ctr, cfg)

        if patience_ctr >= cfg.early_stop_patience:
            print(f"Early stopping triggered at epoch {epoch} "
                  f"(no val BLEU-4 improvement for {cfg.early_stop_patience} consecutive epochs).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        best_ckpt_path = os.path.join(out_dir, "model1_best.pt")
        torch.save(best_state, best_ckpt_path)
        print(f"Best model checkpoint saved to: {best_ckpt_path}")

    plot_training_curves(history, best_epoch, out_dir)
    return model, history, best_epoch


def plot_training_curves(history, best_epoch, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, history["train_loss"], label="Train loss (Cross-Entropy)", color="#1f77b4", linewidth=2)
    plt.plot(epochs, history["val_loss"], label="Val loss (Cross-Entropy)", color="#ff7f0e", linewidth=2)
    if best_epoch > 0:
        plt.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Model 1 (GRU Seq2Seq+Attn): Training vs Validation Loss")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot_A_loss_curve.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, history["lr"], marker="o", markersize=4, color="#2ca02c", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Model 1: Learning-Rate Schedule (ReduceLROnPlateau)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot_B_lr_schedule.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, history["val_bleu4"], color="#d62728", linewidth=2, label="Val BLEU-4")
    if best_epoch > 0 and best_epoch <= len(history["val_bleu4"]):
        best_val = history["val_bleu4"][best_epoch - 1]
        plt.scatter([best_epoch], [best_val], color="blue", s=60, zorder=5, label=f"Best epoch ({best_epoch}, BLEU={best_val:.2f})")
        plt.axvline(best_epoch, color="gray", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("BLEU-4 Score")
    plt.title("Model 1: Validation BLEU-4 per Epoch")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot_C_val_bleu4.png"), dpi=150)
    plt.close()


# ==============================================================================
# 8. GFLOPs & PARAMETER ANALYSIS
# ==============================================================================

def _gru_macs(input_size: int, hidden_size: int, num_layers: int, seq_len: int,
              bidirectional: bool = False) -> int:
    directions = 2 if bidirectional else 1
    total = 0
    for layer in range(num_layers):
        in_size = input_size if layer == 0 else hidden_size * directions
        total += 3 * (in_size + hidden_size) * hidden_size * directions
    return total * seq_len


def analyze_model(model: Seq2Seq, cfg: Config, sample_src_len=150, device="cpu"):
    total_params, trainable_params = model.count_parameters()
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())

    enc = model.encoder
    proj_macs = enc.proj.in_features * enc.proj.out_features * sample_src_len
    enc_gru_macs = _gru_macs(
        input_size=cfg.embed_dim, hidden_size=cfg.enc_hidden, num_layers=cfg.enc_layers,
        seq_len=sample_src_len, bidirectional=True,
    )
    enc_macs = proj_macs + enc_gru_macs

    enc_dim = cfg.enc_hidden * 2
    T = sample_src_len
    attn_macs = (cfg.dec_hidden * cfg.attn_dim) + (T * enc_dim * cfg.attn_dim) \
        + (T * cfg.attn_dim) + (T * enc_dim)

    dec_gru_macs = _gru_macs(
        input_size=cfg.dec_embed_dim + enc_dim, hidden_size=cfg.dec_hidden, num_layers=cfg.dec_layers,
        seq_len=1, bidirectional=False,
    )
    vocab_size = len(model.vocab)
    out_macs = (cfg.dec_hidden + enc_dim + cfg.dec_embed_dim) * vocab_size
    dec_macs = attn_macs + dec_gru_macs + out_macs

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "encoder_params": enc_params,
        "decoder_params": dec_params,
        "encoder_forward_MACs": enc_macs,
        "encoder_forward_GFLOPs": 2 * enc_macs / 1e9,
        "decoder_step_MACs": dec_macs,
        "decoder_step_GFLOPs": 2 * dec_macs / 1e9,
        "assumed_src_len": sample_src_len,
    }


def format_gflops_report(report, target_len_estimate=15):
    total_gflops_full_pass = (
        report["encoder_forward_GFLOPs"] + report["decoder_step_GFLOPs"] * target_len_estimate
    )
    return "\n".join([
        "GFLOPs / Parameter Analysis -- Model 1 (GRU Seq2Seq + Attention)",
        "=" * 65,
        f"Total parameters:              {report['total_params']:,}",
        f"Trainable parameters:          {report['trainable_params']:,}",
        f"  Encoder parameters:          {report['encoder_params']:,.0f}",
        f"  Decoder parameters:          {report['decoder_params']:,.0f}",
        "-" * 65,
        f"Encoder forward pass (src_len={report['assumed_src_len']} frames):",
        f"  MACs:   {report['encoder_forward_MACs']:,.0f}",
        f"  GFLOPs: {report['encoder_forward_GFLOPs']:.4f}",
        "Decoder, per autoregressive step:",
        f"  MACs:   {report['decoder_step_MACs']:,.0f}",
        f"  GFLOPs: {report['decoder_step_GFLOPs']:.6f}",
        "-" * 65,
        f"Estimated full inference GFLOPs (encoder + {target_len_estimate}-token decode): "
        f"{total_gflops_full_pass:.4f} GFLOPs",
        "=" * 65,
    ])


# ==============================================================================
# 9. FINAL MODEL EXPORT (.pkl)
# ==============================================================================

def save_final_model_pkl(path, model: Seq2Seq, vocab: Vocab, cfg: Config, metrics: dict = None):
    """
    Saves a self-contained pickle with everything needed to reload the model later:
    state_dict (as plain CPU tensors), vocab itos/stoi, and the config used to build it.
    Reload with:
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        cfg = Config(**bundle["config"])
        vocab = Vocab.__new__(Vocab); vocab.itos = bundle["vocab_itos"]; vocab.stoi = bundle["vocab_stoi"]
        model = Seq2Seq(cfg, vocab)
        model.load_state_dict(bundle["model_state_dict"])
    """
    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    bundle = {
        "model_state_dict": cpu_state_dict,
        "config": asdict(cfg),
        "vocab_itos": vocab.itos,
        "vocab_stoi": vocab.stoi,
        "metrics": metrics or {},
    }
    with open(path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)


# ==============================================================================
# 10. MAIN EXECUTION
# ==============================================================================

def main():
    global NUM_WORKERS, MAX_BATCH_FRAMES
    p = argparse.ArgumentParser(description="Model 1: GRU Seq2Seq + Attention (local version)")
    p.add_argument("--out-dir", type=str, default=os.path.join(HERE, "outputs_model1"))
    p.add_argument("--data-dir", type=str, default=None,
                   help="Data folder (default: ./Data or ../Data relative to this file)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--train-size", type=int, default=0, help="0 = all train clips")
    p.add_argument("--val-size", type=int, default=0, help="0 = all val clips")
    p.add_argument("--test-size", type=int, default=0, help="0 = all test clips")
    p.add_argument("--eval-train-size", type=int, default=2000,
                   help="clips of TRAIN used for the final train-split metrics row (0 = all; slow)")
    p.add_argument("--min-frames", type=int, default=0, help="0 = keep every clip (default)")
    p.add_argument("--max-batch-frames", type=int, default=0,
                   help="cap on (longest clip x clips in batch); 0 = batch-size x 300. Long clips get "
                        "smaller batches instead of being truncated")
    p.add_argument("--no-beam", action="store_true", help="use greedy instead of beam search on the test split")
    p.add_argument("--workers", type=int, default=0, help="DataLoader workers (Windows: try 2-4)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-resume", action="store_true",
                   help="Ignore any existing checkpoint in --out-dir and start from scratch.")
    args = p.parse_args()

    NUM_WORKERS = args.workers
    MAX_BATCH_FRAMES = args.max_batch_frames
    set_data_paths(resolve_data_dir(args.data_dir))
    print(f"Data folder: {DATA_DIR}")
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = Config(max_epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)

    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"CUDA GPU active: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU (training will be slow; a GPU is strongly recommended).")

    # 1. Data (all clips unless a --*-size is given)
    train_idx = build_split_index("train", args.train_size, cfg.seed, args.min_frames)
    val_idx = build_split_index("val", args.val_size, cfg.seed, args.min_frames)
    test_idx = build_split_index("test", args.test_size, cfg.seed, args.min_frames)
    print(f"Dataset split count: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} clips")

    # 2. Vocabulary (built from the clips used for training)
    vocab = Vocab(train_idx["SENTENCE"].tolist(), max_size=cfg.vocab_size)
    print(f"Vocabulary size: {len(vocab)} tokens")

    train_ds = KeypointTranslationDataset(train_idx, vocab, cfg)
    val_ds = KeypointTranslationDataset(val_idx, vocab, cfg)
    test_ds = KeypointTranslationDataset(test_idx, vocab, cfg)

    # 3. Model
    model = Seq2Seq(cfg, vocab).to(device)
    total_p, train_p = model.count_parameters()
    print(f"Total Model Parameters: {total_p:,} | Trainable: {train_p:,}")

    # 4. Training (auto-resumes from model1_checkpoint.pt in out_dir unless --no-resume)
    model, history, best_epoch = train_model(model, cfg, train_ds, val_ds, vocab, device, args.out_dir,
                                              resume=not args.no_resume)

    # 5. Performance metrics (train subset / val / test)
    eval_train_idx = train_idx
    if args.eval_train_size and len(train_idx) > args.eval_train_size:
        eval_train_idx = train_idx.sample(n=args.eval_train_size, random_state=cfg.seed).reset_index(drop=True)
    eval_sets = {
        "train": KeypointTranslationDataset(eval_train_idx, vocab, cfg),
        "val": val_ds,
        "test": test_ds,
    }
    results, sample_outputs = {}, {}
    for split, ds in eval_sets.items():
        loader = make_loader(ds, cfg.batch_size, False, vocab.pad_id, device)
        use_beam = (split == "test") and not args.no_beam
        print(f"Evaluating {split} ({len(ds)} clips, {'beam' if use_beam else 'greedy'}) ...")
        metrics, triples = evaluate_split(model, loader, device, pad_id=vocab.pad_id,
                                           label_smoothing=cfg.label_smoothing, use_beam=use_beam,
                                           beam_width=cfg.beam_width, max_len=cfg.max_tgt_len)
        results[split] = metrics
        sample_outputs[split] = triples
        print(f"[{split.upper()}] Loss={metrics['loss']:.4f} | BLEU-1={metrics['bleu1']:.2f} | "
              f"BLEU-2={metrics['bleu2']:.2f} | BLEU-3={metrics['bleu3']:.2f} | "
              f"BLEU-4={metrics['bleu4']:.2f} | ROUGE-L={metrics['rougeL']:.2f}")

    metrics_df = pd.DataFrame(results).T[["loss", "bleu1", "bleu2", "bleu3", "bleu4", "rougeL"]]
    metrics_df.index.name = "split"
    metrics_csv_path = os.path.join(args.out_dir, "model1_metrics_train_val_test.csv")
    metrics_df.to_csv(metrics_csv_path)
    print(f"\nSaved metrics to: {metrics_csv_path}")
    print(metrics_df.round(2).to_string())

    # 6. Sample test translations
    sample_path = os.path.join(args.out_dir, "model1_sample_test_translations.txt")
    with open(sample_path, "w", encoding="utf-8") as fh:
        fh.write(f"Model 1 (GRU Seq2Seq + Attention) -- Sample TEST Translations "
                 f"({'Beam Width ' + str(cfg.beam_width) if not args.no_beam else 'Greedy'})\n")
        fh.write("=" * 80 + "\n\n")
        _smp = sample_outputs["test"]
        for clip, ref, hyp in random.Random(0).sample(_smp, min(25, len(_smp))):
            fh.write(f"Clip:       {clip}\nReference:  {ref}\nHypothesis: {hyp}\n" + "-" * 80 + "\n")
    print(f"Saved sample test translations to: {sample_path}")

    # 7. GFLOPs & parameter report
    report = analyze_model(model, cfg, sample_src_len=300, device=device)
    report_text = format_gflops_report(report)
    gflops_path = os.path.join(args.out_dir, "model1_gflops_report.txt")
    with open(gflops_path, "w", encoding="utf-8") as fh:
        fh.write(report_text)
    print(f"\nSaved GFLOPs report to: {gflops_path}")
    print("\n" + report_text)

    # 8. Final model export (.pkl: weights + vocab + config)
    final_pkl_path = os.path.join(args.out_dir, "model1_final.pkl")
    save_final_model_pkl(final_pkl_path, model, vocab, cfg, metrics=results)
    print(f"Saved final model bundle (.pkl) to: {final_pkl_path}")

    print(f"\nAll outputs saved in: {args.out_dir}")


if __name__ == "__main__":
    main()
