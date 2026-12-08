%%writefile prepare_data.py
"""
Unified data prep for train / val / test splits.

Face landmarks are downsampled to FACE_INDICES (120 of the original 478)
at load time, to match the reduced adjacency graph in stgcn_lstm_model.py.
Pose (33) and both hands (21+21) stay full-resolution - those carry the
actual sign meaning.

Broken zero-frame clips (from extraction failures) are filtered out here
so they never enter training or skew evaluation metrics.
"""

import os
import json
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from stgcn_lstm_model import FACE_INDICES

NPZ_KEY_ORDER = ["pose", "hand_left", "hand_right", "face"]


def load_keypoint_file(path):
    data = np.load(path)

    if isinstance(data, np.lib.npyio.NpzFile):
        if all(key in data.files for key in NPZ_KEY_ORDER):
            pose = data["pose"]
            hand_left = data["hand_left"]
            hand_right = data["hand_right"]
            face = data["face"][:, FACE_INDICES, :]  # 478 -> 120
            return np.concatenate([pose, hand_left, hand_right, face], axis=1)

        for key in ("keypoints", "arr", "data", "bfh"):
            if key in data.files:
                return data[key]
        return data[data.files[0]]

    return data  # plain .npy


def list_keypoint_files(folder):
    return sorted(
        f for f in os.listdir(folder)
        if f.endswith(".npy") or f.endswith(".npz")
    )


def norm_key(name: str) -> str:
    name = name.replace(".npy", "").replace(".npz", "")
    return name.rsplit("-rgb_", 1)[0]


def load_transcripts(path):
    if path.endswith(".xlsx") or path.endswith(".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python")

    before = len(df)
    bad_mask = (df.astype(str) == "#NAME?").any(axis=1)
    df = df[~bad_mask].copy()
    print(f"  {os.path.basename(path)}: {before} rows total, "
          f"{before - len(df)} corrupted dropped, {len(df)} usable")

    lookup = {}
    for _, row in df.iterrows():
        key = norm_key(str(row["SENTENCE_NAME"]))
        lookup[key] = str(row["SENTENCE"])
    return lookup


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def tokenize(sentence: str):
    sentence = sentence.lower().strip()
    return re.findall(r"\w+|[^\w\s]", sentence)


def build_vocab(sentences, min_freq=2):
    """min_freq=2 drops words appearing only once in the whole training
    set. Those singletons can never be learned reliably from one example,
    and each one adds a full row to the output projection matrix - so
    dropping them shrinks the model and removes noise the decoder would
    otherwise have to model."""
    word_counts = {}
    for s in sentences:
        for tok in tokenize(s):
            word_counts[tok] = word_counts.get(tok, 0) + 1

    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    kept = [w for w, c in word_counts.items() if c >= min_freq]
    for word in sorted(kept, key=lambda w: word_counts[w], reverse=True):
        vocab[word] = len(vocab)

    dropped = len(word_counts) - len(kept)
    print(f"Vocabulary size: {len(vocab)} (including {len(SPECIAL_TOKENS)} special tokens; "
          f"{dropped} singleton words dropped at min_freq={min_freq})")
    return vocab


def encode_sentence(sentence, vocab, max_len):
    tokens = ["<bos>"] + tokenize(sentence) + ["<eos>"]
    ids = [vocab.get(t, vocab["<unk>"]) for t in tokens]
    if len(ids) >= max_len:
        ids = ids[:max_len]
    else:
        ids = ids + [vocab["<pad>"]] * (max_len - len(ids))
    return ids


def compute_fixed_seq_len(train_dir, percentile=95):
    files = list_keypoint_files(train_dir)
    lengths = []
    for f in files:
        arr = load_keypoint_file(os.path.join(train_dir, f))
        if arr.shape[0] == 0:
            continue
        lengths.append(arr.shape[0])
    seq_len = int(np.percentile(lengths, percentile))
    print(f"Computed fixed_seq_len = {seq_len} (p{percentile} of {len(lengths)} valid train clips, "
          f"{len(files) - len(lengths)} zero-frame clips excluded)")
    return seq_len


class SLTDataset(Dataset):
    def __init__(self, npy_dir, transcript_lookup, vocab, max_seq_len, max_text_len=40):
        self.npy_dir = npy_dir
        self.vocab = vocab
        self.max_seq_len = max_seq_len
        self.max_text_len = max_text_len

        all_files = list_keypoint_files(npy_dir)
        self.clip_names = []
        skipped_zero_frame = 0
        for fname in all_files:
            key = norm_key(fname)
            if key not in transcript_lookup:
                continue
            try:
                arr = load_keypoint_file(os.path.join(npy_dir, fname))
            except Exception as e:
                print(f"  WARNING: could not load {fname} ({e}) - skipping.")
                skipped_zero_frame += 1
                continue
            if arr.shape[0] == 0:
                skipped_zero_frame += 1
                continue
            self.clip_names.append((fname, transcript_lookup[key]))

        if skipped_zero_frame:
            print(f"  WARNING: skipped {skipped_zero_frame} broken/zero-frame "
                  f"clips in {os.path.basename(npy_dir)}")

        print(f"Dataset ready ({os.path.basename(npy_dir)}): "
              f"{len(self.clip_names)} clips matched (out of {len(all_files)} files found)")

    def __len__(self):
        return len(self.clip_names)

    def _pad_or_truncate(self, seq):
        T = seq.shape[0]
        if T >= self.max_seq_len:
            return seq[:self.max_seq_len]
        pad_shape = (self.max_seq_len - T,) + seq.shape[1:]
        pad = np.zeros(pad_shape, dtype=seq.dtype)
        return np.concatenate([seq, pad], axis=0)

    def __getitem__(self, idx):
        fname, sentence = self.clip_names[idx]
        seq = load_keypoint_file(os.path.join(self.npy_dir, fname))
        seq = self._pad_or_truncate(seq)
        token_ids = encode_sentence(sentence, self.vocab, self.max_text_len)
        return (
            torch.from_numpy(seq.astype(np.float32)),
            torch.tensor(token_ids, dtype=torch.long),
            sentence,
        )