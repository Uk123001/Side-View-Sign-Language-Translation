r"""
run_model2_demo.py  -  run Model 2 (ST-GCN + Pyramidal LSTM + attention) on the
local Data directory.

Put this file in  ...\Assignment 3\   (next to Model_2.py).  Expected layout:

    Assignment 3\
        Model_2.py
        run_model2_demo.py            <- this file
        Data\
            Keypoint Extraction\
                frame_counts\frame_counts_{train,val,test}.csv
                test_keypoints\*.npz
                train_keypoints\ val_keypoints\
            Translations\how2sign_{train,val,test}.csv

Usage (from the Assignment 3 folder):

    python run_model2_demo.py                          # first clip in test_keypoints
    python run_model2_demo.py --npz "Data\\Keypoint Extraction\\test_keypoints\\_fZbAxSSbX4_0-5-rgb_side.npz"
    python run_model2_demo.py --n 5                    # 5 random test clips (+ BLEU if sacrebleu installed)
    python run_model2_demo.py --ckpt model2_best.pt    # use trained weights

IMPORTANT: without --ckpt the network has RANDOM weights, so the predicted
sentence will be gibberish.  The script then only demonstrates the data flow
(file -> (T,195,3) tensor -> ST-GCN -> pyramid T -> T/2 -> T/4 -> decoder).
"""

import os
import re
import sys
import glob
import random
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from Model_2 import (STGCNPyramidalSignTranslator, lengths_to_mask,   # noqa: E402
                     FACE_STRIDE, TOTAL_N)

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
DATA = os.path.join(HERE, "Data")
KP_ROOT = os.path.join(DATA, "Keypoint Extraction")
FC_DIR = os.path.join(KP_ROOT, "frame_counts")
TR_DIR = os.path.join(DATA, "Translations")

MAX_FRAMES = None      # None = NEVER truncate frames (use every frame of the clip)
MAX_TGT_LEN = 60
VOCAB_SIZE = 5000

# ----------------------------------------------------------------------------
# Vocabulary (same specials/order as the Model-1 script: pad=0, sos=1, eos=2, unk=3)
# ----------------------------------------------------------------------------
PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"


def tokenize(s):
    if not isinstance(s, str):
        return []
    s = s.strip().lower()
    s = re.sub(r"([.,!?;:])", r" \1 ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split(" ") if s else []


class Vocab:
    def __init__(self, sentences=None, max_size=VOCAB_SIZE, itos=None):
        if itos is None:
            counter = Counter()
            for s in sentences:
                counter.update(tokenize(s))
            itos = [PAD, SOS, EOS, UNK] + [
                w for w, _ in counter.most_common(max_size - 4)]
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def decode(self, ids):
        words = []
        for i in ids:
            i = int(i)
            if i == 2:            # EOS
                break
            if i in (0, 1):       # PAD / SOS
                continue
            words.append(self.itos[i] if 0 <= i < len(self.itos) else UNK)
        return " ".join(words)


# ----------------------------------------------------------------------------
# CSV helpers (same join logic as the Kaggle reference script)
# ----------------------------------------------------------------------------
def join_key(name):
    """'-abc_0-5-rgb_side.mp4' / '-abc_0-5-rgb_front' -> '-abc_0-5'"""
    base = os.path.splitext(name)[0] if name.lower().endswith((".mp4", ".npz")) else name
    return base.split("-rgb_")[0]


def load_translations(split):
    path = os.path.join(TR_DIR, f"how2sign_{split}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, sep="\t")
    df["key"] = df["SENTENCE_NAME"].apply(join_key)
    return df


def load_frame_counts(split):
    path = os.path.join(FC_DIR, f"frame_counts_{split}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["key"] = df["clip_name"].apply(join_key)
    return df


def build_vocab():
    """Vocab from the TRAIN translations (must match what the checkpoint used)."""
    tr = load_translations("train")
    if tr is None:
        print("[warn] how2sign_train.csv not found -> building vocab from test "
              "sentences (fine for a random-weights demo, wrong for a checkpoint)")
        tr = load_translations("test")
    return Vocab(tr["SENTENCE"].dropna().astype(str).tolist())


# ----------------------------------------------------------------------------
# .npz  ->  (T, 195, 3) model input
# ----------------------------------------------------------------------------
def npz_to_nodes(path):
    d = np.load(path)
    pose, hl, hr, face = (d[k].astype(np.float32)
                          for k in ("pose", "hand_left", "hand_right", "face"))
    face = face[:, ::FACE_STRIDE]                      # 478 -> 120 (every 4th)
    nodes = np.concatenate([pose, hl, hr, face], axis=1)   # (T, 195, 3)
    nodes = np.nan_to_num(nodes)

    missing = np.abs(nodes).sum(-1) == 0               # undetected landmarks stay 0

    # centre on shoulder midpoint (per frame), scale by median shoulder width
    l_sh, r_sh = pose[:, 11, :2], pose[:, 12, :2]
    centre = (l_sh + r_sh) / 2.0
    width = np.linalg.norm(l_sh - r_sh, axis=1)
    good = width[width > 1e-3]
    scale = float(np.median(good)) if len(good) else 1.0   # per-CLIP scale: robust to
    # a single frame where the shoulders are mis-detected / nearly overlapping
    nodes[..., 0] = (nodes[..., 0] - centre[:, None, 0]) / scale
    nodes[..., 1] = (nodes[..., 1] - centre[:, None, 1]) / scale
    nodes = np.clip(nodes, -10.0, 10.0)
    nodes[missing] = 0.0

    if MAX_FRAMES:
        nodes = nodes[:MAX_FRAMES]
    assert nodes.shape[1:] == (TOTAL_N, 3), nodes.shape
    return nodes, {k: (d[k] == 0).all() for k in d.files}


def find_npz(arg_path, n, seed):
    if arg_path:
        return [arg_path]
    files = sorted(glob.glob(os.path.join(KP_ROOT, "test_keypoints", "**", "*.npz"),
                             recursive=True))
    if not files:
        sys.exit(f"No .npz files under {os.path.join(KP_ROOT, 'test_keypoints')}")
    if n <= 1:
        return files[:1]
    random.Random(seed).shuffle(files)
    return files[:n]


# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------
def load_model(vocab, ckpt_path, device):
    vocab_size = len(vocab)
    state = None
    if ckpt_path:
        ck = torch.load(ckpt_path, map_location="cpu")
        state = ck
        if isinstance(ck, dict):
            for k in ("model_state", "model_state_dict", "state_dict", "model"):
                if k in ck and isinstance(ck[k], dict):
                    state = ck[k]
                    break
            if "vocab" in ck and isinstance(ck["vocab"], (list, tuple)):
                vocab = Vocab(itos=ck["vocab"])
                vocab_size = len(vocab)
        w = state.get("decoder.output_proj.weight")
        if w is not None and w.shape[0] != vocab_size:
            sys.exit(f"Checkpoint vocab = {w.shape[0]} but built vocab = {vocab_size}. "
                     "Rebuild the vocab the same way as in training.")
    model = STGCNPyramidalSignTranslator(vocab_size=vocab_size).to(device)
    if state is not None:
        model.load_state_dict(state)
        print(f"[ok] loaded weights from {ckpt_path}")
    else:
        print("[warn] NO checkpoint -> random weights, output will be gibberish")
    return model.eval(), vocab


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", help="path to one keypoint .npz (default: first in test_keypoints)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1, help="number of clips (random if >1)")
    ap.add_argument("--ckpt", help="trained Model-2 weights (.pt)")
    ap.add_argument("--max-len", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = torch.device(a.device)

    trans = load_translations(a.split)
    fcs = load_frame_counts(a.split)
    if trans is None or fcs is None:
        print(f"[warn] missing translations/frame-count CSV for split '{a.split}' in {DATA}")

    vocab = build_vocab()
    model, vocab = load_model(vocab, a.ckpt, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f}M | vocab: {len(vocab)} | device: {device}\n")

    hyps, refs = [], []
    for path in find_npz(a.npz, a.n, a.seed):
        stem = os.path.splitext(os.path.basename(path))[0]
        key = join_key(stem)
        print("=" * 78)
        print("clip      :", stem)

        nodes, all_zero = npz_to_nodes(path)
        T = nodes.shape[0]
        print(f"keypoints : {T} frames -> tensor (T,N,C) = {nodes.shape}")
        empty = [k for k, z in all_zero.items() if z]
        if empty:
            print(f"            note: all-zero (undetected) streams in this file: {empty}")

        # ---- frame-count CSV cross-check ----
        if fcs is not None:
            row = fcs[fcs["key"] == key]
            if len(row):
                r = row.iloc[0]
                print(f"frame_counts.csv: sampled={r['sampled_frame_count']} "
                      f"source={r['source_frame_count']} fps={r['fps']} "
                      f"(npz frames={T}{'  OK' if int(r['sampled_frame_count']) == T else '  MISMATCH'})")
            else:
                print("frame_counts.csv: no row for this clip")

        # ---- reference sentence ----
        ref = None
        if trans is not None:
            row = trans[trans["key"] == key]
            if len(row):
                ref = str(row.iloc[0]["SENTENCE"])
                print(f"reference : {ref}")
            else:
                print("reference : (clip not found in translations CSV)")

        # ---- encoder walk-through ----
        x = torch.from_numpy(nodes).unsqueeze(0).to(device)          # (1,T,195,3)
        mask = lengths_to_mask(torch.tensor([T], device=device), T)
        with torch.no_grad():
            enc_out, (h, c), enc_mask = model.encoder(x, mask)
            L2 = (T + 1) // 2
            L4 = (L2 + 1) // 2
            print(f"pyramid   : T={T} -> {L2} -> {L4}  | encoder memory {tuple(enc_out.shape)} "
                  f"| h {tuple(h.shape)} | valid mem steps {int(enc_mask.sum())}")

            out = model.generate(x, mask, sos_idx=1, eos_idx=2, max_len=a.max_len,
                                 temperature=a.temperature, top_p=a.top_p)
        hyp = vocab.decode(out[0].tolist())
        print(f"predicted : {hyp if hyp else '(empty)'}")

        if ref is not None:
            hyps.append(hyp)
            refs.append(ref)

    # ---- corpus metrics for multi-clip runs ----
    if a.n > 1 and refs:
        try:
            import sacrebleu
            bleu = sacrebleu.corpus_bleu(hyps, [refs])
            print("=" * 78)
            print(f"corpus BLEU over {len(refs)} clips: {bleu.score:.2f}")
        except ImportError:
            print("(pip install sacrebleu to get BLEU)")


if __name__ == "__main__":
    main()
