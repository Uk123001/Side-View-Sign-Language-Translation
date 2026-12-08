# Sign2Text Pipeline — Complete Code (Latest Version)

This document contains every cell of the working pipeline, in run order, exactly as
used to produce the BLEU-4 = 1.14 result. Paste each section into its own Kaggle
notebook cell, top to bottom.

---

## Cell 1 — Config

```python
import os, re, math, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

random.seed(42)
torch.manual_seed(42)

DATASET_ROOT = "/kaggle/input/datasets/samyuktha241412/slt-fulldataset-baseline"

def find_split_dir(root, must_contain):
    candidates = []
    for dirpath, dirnames, filenames in os.walk(root):
        if must_contain in os.path.basename(dirpath) and any(f.endswith(".npz") for f in filenames):
            candidates.append(dirpath)
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.count(os.sep))[0]

SPLIT_DIRS = {
    "train": find_split_dir(DATASET_ROOT, "train"),
    "val":   find_split_dir(DATASET_ROOT, "val_keypoints"),
    "test":  find_split_dir(DATASET_ROOT, "test_keypoints"),
}
print("--- RESOLVED SPLIT DIRECTORIES ---")
for split, d in SPLIT_DIRS.items():
    print(f"{split:5s}: {d}")
assert all(SPLIT_DIRS.values()), "One or more split directories could not be resolved."

TRANSLATION_FILES = {"train": "how2sign_train.csv", "val": "how2sign_val.csv", "test": "how2sign_test.csv"}
TRANSLATIONS_DIR = DATASET_ROOT

# ---- keypoint spec ----
POSE_SLICE = slice(11, 22)   # 11 landmarks; pose_sel[:,0,:]=left_shoulder(11), [:,1,:]=right_shoulder(12)
FACE_IDX   = [10, 152, 234, 454, 1, 13]   # forehead, chin, cheeks, nose, lip
N_KEYPOINTS   = 59
COORD_DIMS    = 3
FLAT_DIM      = N_KEYPOINTS * COORD_DIMS
TARGET_FRAMES = 180

# ---- architecture: reduced capacity (Cabot et al. ablation on How2Sign found
# 3 layers/4 heads clearly outperforms 6 layers/8 heads at this data scale) ----
D_MODEL, N_HEAD = 256, 4
N_ENCODER_LAYERS, N_DECODER_LAYERS = 3, 3
DIM_FEEDFORWARD = 1024
DROPOUT = 0.2
LABEL_SMOOTHING = 0.1
WEIGHT_DECAY = 0.01

# ---- optimization ----
LEARNING_RATE = 4e-4
WARMUP_STEPS_LITERAL = 5000
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 16          # effective batch size 256
GRAD_CLIP_NORM = 1.0
ENCODER_STRIDE = 2             # halves the encoder's self-attention sequence length

MAX_EPOCHS = 150
MIN_EPOCHS = 15
PATIENCE = 8
TOKENIZER_VOCAB_SIZE = 8000
MAX_TGT_LEN = 128
CHECKPOINT_PATH = "/kaggle/working/best_checkpoint.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
print(f"Architecture: D_MODEL={D_MODEL}, layers={N_ENCODER_LAYERS}+{N_DECODER_LAYERS}, "
      f"heads={N_HEAD}, dropout={DROPOUT}, encoder_stride={ENCODER_STRIDE}")
```

---

## Cell 2 — Keypoint Selection, Centering, Resize, Normalization

```python
def load_and_combine_npz(path):
    """STEP 1: slice + concatenate to a (T, 59, 3) array.
    Two centering operations, serving different purposes:
    1. Global root centering (mid-shoulder): applied to POSE and FACE. Removes
       absolute screen position / signer distance-from-camera as a variable.
    2. Hand-relative centering (wrist-centered): makes hand SHAPE invariant to
       where the hand sits relative to the arm/body."""
    with np.load(path) as data:
        pose   = data["pose"]        # (T, 33, 3)
        hand_l = data["hand_left"]   # (T, 21, 3)
        hand_r = data["hand_right"]  # (T, 21, 3)
        face   = data["face"]        # (T, 478, 3)

    pose_sel = pose[:, POSE_SLICE, :]         # (T, 11, 3)
    face_sel = face[:, FACE_IDX, :]           # (T, 6, 3)

    root = (pose_sel[:, 0:1, :] + pose_sel[:, 1:2, :]) / 2.0   # per-frame mid-shoulder
    pose_sel_centered = pose_sel - root
    face_sel_centered = face_sel - root

    hand_l_rel = hand_l - hand_l[:, 0:1, :]
    hand_r_rel = hand_r - hand_r[:, 0:1, :]

    combined = np.concatenate(
        [pose_sel_centered, hand_l_rel, hand_r_rel, face_sel_centered], axis=1
    )  # (T, 59, 3)
    return combined


def resize_temporal(arr, target_len=TARGET_FRAMES):
    """1D linear interpolation along time -> fixed T=180 (both up- and down-sample)."""
    T, N, C = arr.shape
    if T == target_len:
        return arr
    if T < 2:
        return np.repeat(arr, target_len, axis=0)[:target_len]
    old_idx = np.linspace(0, T - 1, num=T)
    new_idx = np.linspace(0, T - 1, num=target_len)
    flat = arr.reshape(T, N * C)
    out = np.empty((target_len, N * C), dtype=arr.dtype)
    for k in range(N * C):
        out[:, k] = np.interp(new_idx, old_idx, flat[:, k])
    return out.reshape(target_len, N, C)


def minmax_normalize(arr, eps=1e-6):
    """Min-max scale each coordinate axis to [0, 1], per clip (no cross-split leakage)."""
    mn = arr.min(axis=(0, 1), keepdims=True)
    mx = arr.max(axis=(0, 1), keepdims=True)
    return (arr - mn) / (mx - mn + eps)


def derive_sentence_id(npz_filename):
    """<SENTENCE_ID>-<view_num>-rgb_<view_name>.npz -> SENTENCE_ID"""
    stem = npz_filename.replace(".npz", "")
    m = re.match(r"^(.*)-\d+-rgb_\w+$", stem)
    return m.group(1) if m else stem


_test_cases = {
    "--7E2sU6zP4_10-5-rgb_side.npz": "--7E2sU6zP4_10",
    "--7E2sU6zP4_11-5-rgb_side.npz": "--7E2sU6zP4_11",
    "--7E2sU6zP4_5-5-rgb_side.npz":  "--7E2sU6zP4_5",
    "--8pSDeC-fg_0-5-rgb_side.npz":  "--8pSDeC-fg_0",
}
print("--- derive_sentence_id regex check ---")
all_passed = True
for fname, expected in _test_cases.items():
    got = derive_sentence_id(fname)
    status = "PASS" if got == expected else "FAIL"
    if got != expected:
        all_passed = False
    print(f"  [{status}] {fname:35s} -> {got!r} (expected {expected!r})")
assert all_passed

_sample_dir = SPLIT_DIRS["train"]
_sample_file = next(f for f in os.listdir(_sample_dir) if f.endswith(".npz"))
_arr = load_and_combine_npz(os.path.join(_sample_dir, _sample_file))
_resized = resize_temporal(_arr)
_normed = minmax_normalize(_resized)
print(f"\n[CELL 2] Sample file: {_sample_file}")
print(f"[CELL 2] Raw {_arr.shape} -> Resized {_resized.shape} -> Range [{_normed.min():.3f}, {_normed.max():.3f}]")
assert _resized.shape == (TARGET_FRAMES, N_KEYPOINTS, COORD_DIMS)

_root_check = (_arr[0, 0, :] + _arr[0, 1, :]) / 2.0
print(f"[CELL 2] Post-centering mid-shoulder position at frame 0 (should be ~[0,0,0]): {_root_check}")
print("[CELL 2] Keypoint selection, global root-centering, resize, normalization defined and verified.")
```

---

## Cell 3 — Sanity Check (Multiple Files)

```python
sample_dir = SPLIT_DIRS["train"]
sample_files = [f for f in os.listdir(sample_dir) if f.endswith(".npz")][:5]
for f in sample_files:
    arr = load_and_combine_npz(os.path.join(sample_dir, f))
    resized = resize_temporal(arr)
    normed = minmax_normalize(resized)
    print(f"{f}: raw {arr.shape} -> resized {resized.shape}, min={normed.min():.3f}, max={normed.max():.3f}")
```

---

## Cell 4 — Translations, Tokenizer, Special-Token Assertions

```python
!pip install -q tokenizers sacrebleu
import re
from tokenizers import BertWordPieceTokenizer
from tokenizers.processors import TemplateProcessing

LEN_OUTLIER_THRESHOLD = 100

def fix_mojibake(s):
    """Repairs lossy UTF-8 corruption where a typographic apostrophe (U+2019) had
    its trailing bytes dropped, leaving only 'â' behind (e.g. 'youâre' -> 'you're')."""
    if not isinstance(s, str):
        return s
    s = s.replace("â", "'")
    for bad, good in {"â€“": "-", "â€": '"', "Â": ""}.items():
        s = s.replace(bad, good)
    return s


def load_translation_df(split):
    path = os.path.join(TRANSLATIONS_DIR, TRANSLATION_FILES[split])
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8")
    df["SENTENCE_ID"] = df["SENTENCE_ID"].astype(str)
    df = df.drop_duplicates(subset="SENTENCE_ID", keep="first")
    df["SENTENCE"] = df["SENTENCE"].apply(fix_mojibake)
    return df


train_translations = load_translation_df("train")
val_translations   = load_translation_df("val")
test_translations  = load_translation_df("test")
for name, df in [("train", train_translations), ("val", val_translations), ("test", test_translations)]:
    print(f"{name}: {len(df)} rows")


def preprocess_for_tokenizer(sentence):
    s = sentence.upper()
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


train_sentences = [preprocess_for_tokenizer(s) for s in train_translations["SENTENCE"].dropna().astype(str)]
tmp_txt_path = "/kaggle/working/train_sentences_for_tokenizer.txt"
with open(tmp_txt_path, "w") as f:
    f.write("\n".join(train_sentences))

bert_tokenizer = BertWordPieceTokenizer(lowercase=False, strip_accents=False)
bert_tokenizer.train(files=[tmp_txt_path], vocab_size=TOKENIZER_VOCAB_SIZE, min_frequency=1,
                      special_tokens=["[PAD]", "[UNK]", "[START]", "[END]"])
PAD_ID = bert_tokenizer.token_to_id("[PAD]")
UNK_ID = bert_tokenizer.token_to_id("[UNK]")
BOS_ID = bert_tokenizer.token_to_id("[START]")
EOS_ID = bert_tokenizer.token_to_id("[END]")
bert_tokenizer.post_processor = TemplateProcessing(
    single="[START] $A [END]", special_tokens=[("[START]", BOS_ID), ("[END]", EOS_ID)],
)
VOCAB_SIZE = bert_tokenizer.get_vocab_size()

assert bert_tokenizer.token_to_id("[PAD]") == PAD_ID, "PAD_ID mismatch!"
assert bert_tokenizer.token_to_id("[START]") == BOS_ID, "BOS_ID mismatch!"
assert bert_tokenizer.token_to_id("[END]") == EOS_ID, "EOS_ID mismatch!"
assert bert_tokenizer.token_to_id("[UNK]") == UNK_ID, "UNK_ID mismatch!"
print(f"[CELL 4] Special token IDs verified: PAD={PAD_ID}, UNK={UNK_ID}, BOS={BOS_ID}, EOS={EOS_ID}, VOCAB_SIZE={VOCAB_SIZE}")


def encode_sentence(sentence, max_len=None):
    ids = bert_tokenizer.encode(preprocess_for_tokenizer(sentence)).ids
    if max_len is not None and len(ids) > max_len:
        ids = ids[:max_len - 1] + [EOS_ID]
    return ids


def decode_ids(ids):
    return bert_tokenizer.decode(ids, skip_special_tokens=True)


def filter_length_outliers(df, label):
    """TRAIN ONLY -- drops rows likely containing multiple concatenated sentences.
    val/test are never filtered, to preserve exact benchmark row counts."""
    lengths = df["SENTENCE"].dropna().astype(str).apply(lambda s: len(encode_sentence(s)))
    outliers = df[lengths > LEN_OUTLIER_THRESHOLD]
    if len(outliers):
        print(f"[{label}] Dropping {len(outliers)} row(s) with > {LEN_OUTLIER_THRESHOLD} tokens.")
    return df[lengths <= LEN_OUTLIER_THRESHOLD].copy()

train_translations = filter_length_outliers(train_translations, "train")

longest_train = max(len(encode_sentence(s)) for s in train_translations["SENTENCE"].dropna().astype(str))
print(f"Longest tokenized sentence in filtered TRAIN: {longest_train} (MAX_TGT_LEN={MAX_TGT_LEN})")
assert MAX_TGT_LEN >= longest_train
print(f"[CELL 4] Translations loaded, tokenizer trained, outliers filtered. Ready.")
```

---

## Cell 5 — Dataset & DataLoader (Augmentation Train-Only)

```python
def augment_frame_dropout(arr, frame_drop_prob=0.1):
    """Applied to RAW (pre-interpolation) coordinates only. Randomly drops a fraction
    of captured frames before temporal interpolation. Must run BEFORE resize_temporal."""
    T = arr.shape[0]
    if T > 5:
        keep_mask = np.random.rand(T) > frame_drop_prob
        if keep_mask.sum() >= 2:
            arr = arr[keep_mask]
    return arr


def augment_jitter(arr, jitter_std=0.01):
    """Applied to NORMALIZED [0,1] coordinates only, after minmax_normalize -- keeps
    jitter_std a fixed fraction of range for every clip."""
    noise = np.random.normal(0, jitter_std, size=arr.shape).astype(arr.dtype)
    return arr + noise


class SLTKeypointDataset(Dataset):
    def __init__(self, split):
        self.split = split
        self.dir = SPLIT_DIRS[split]
        self.files = sorted(f for f in os.listdir(self.dir) if f.endswith(".npz"))
        tdf = {"train": train_translations, "val": val_translations, "test": test_translations}[split]
        id_to_sentence = dict(zip(tdf["SENTENCE_ID"], tdf["SENTENCE"]))

        self.samples = []
        unmatched = 0
        for f in self.files:
            sid = derive_sentence_id(f)
            sentence = id_to_sentence.get(sid)
            if sentence is not None and str(sentence).strip():
                self.samples.append((f, sentence))
            else:
                unmatched += 1
        print(f"[{split.upper()}] {len(self.samples)} matched clips ({unmatched} unmatched)")

        before = len(self.samples)
        self.samples = [
            (fn, s) for (fn, s) in self.samples
            if np.load(os.path.join(self.dir, fn))["pose"].shape[0] > 0
        ]
        if before != len(self.samples):
            print(f"[{split.upper()}] Filtered out {before - len(self.samples)} zero-frame clip(s)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname, sentence = self.samples[idx]
        arr = load_and_combine_npz(os.path.join(self.dir, fname))

        if self.split == "train":
            arr = augment_frame_dropout(arr)   # raw, pre-interpolation frames only

        arr = resize_temporal(arr)
        arr = minmax_normalize(arr).astype(np.float32)

        if self.split == "train":
            arr = augment_jitter(arr)          # normalized [0,1] coords only

        token_ids = encode_sentence(sentence, max_len=MAX_TGT_LEN)
        return {
            "keypoints": torch.from_numpy(arr),
            "tokens": torch.tensor(token_ids, dtype=torch.long),
            "sentence": sentence,
        }


def collate_fn(batch):
    B = len(batch)
    kp_batch = torch.stack([item["keypoints"] for item in batch], dim=0)  # (B, 180, 59, 3)
    max_tok_len = max(item["tokens"].shape[0] for item in batch)
    tgt_full = torch.full((B, max_tok_len), PAD_ID, dtype=torch.long)
    for i, item in enumerate(batch):
        L = item["tokens"].shape[0]
        tgt_full[i, :L] = item["tokens"]
    return {
        "keypoints": kp_batch,
        "tgt_input": tgt_full[:, :-1],
        "tgt_output": tgt_full[:, 1:],
        "sentences": [item["sentence"] for item in batch],
    }


train_ds = SLTKeypointDataset("train")
val_ds   = SLTKeypointDataset("val")
test_ds  = SLTKeypointDataset("test")

assert len(train_ds) > 0 and len(val_ds) > 0 and len(test_ds) > 0

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

batch = next(iter(train_loader))
print(f"keypoints: {batch['keypoints'].shape}  (expected (B, 180, 59, 3))")
print(f"tgt_input: {batch['tgt_input'].shape}")
print(f"Example sentence: {batch['sentences'][0]}")

test_sentences = [s for _, s in test_ds.samples]
max_tok_len_seen = max(len(encode_sentence(s, max_len=MAX_TGT_LEN)) for s in test_sentences)
print(f"[CELL 5] Longest token sequence across test set after truncation: {max_tok_len_seen} "
      f"(must be <= MAX_TGT_LEN={MAX_TGT_LEN})")
assert max_tok_len_seen <= MAX_TGT_LEN

_a = train_ds[0]["keypoints"]
_b = train_ds[0]["keypoints"]
print(f"[CELL 5] Augmentation check: same train sample fetched twice, identical={torch.equal(_a, _b)} "
      f"(should be False)")
print(f"[CELL 5] Dataset and DataLoaders built successfully for train/val/test.")
```

---

## Cell 6 — Model (Spatial Embedding, Encoder, Decoder, Vocab Projection)

```python
assert D_MODEL % N_HEAD == 0, f"D_MODEL ({D_MODEL}) must be divisible by N_HEAD ({N_HEAD})"


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding. Applies dropout once, internally --
    the ONLY dropout on either embedding path before the transformer layers."""
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class EncoderInputBlock(nn.Module):
    """Strided 1D-CNN spatial embedding. No standalone dropout here -- PositionalEncoding
    below is the only dropout on this path (fixes a prior double-dropout bug)."""
    def __init__(self, flat_dim=FLAT_DIM, d_model=D_MODEL, dropout=DROPOUT, stride=ENCODER_STRIDE):
        super().__init__()
        self.conv = nn.Conv1d(flat_dim, d_model, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.ReLU()
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout, max_len=TARGET_FRAMES + 10)

    def forward(self, keypoints):
        B, T, N, C = keypoints.shape
        x = keypoints.reshape(B, T, N * C).transpose(1, 2)
        x = self.act(self.bn(self.conv(x))).transpose(1, 2)
        return self.pos_enc(x)


class TransformerEncoderModule(nn.Module):
    def __init__(self, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_ENCODER_LAYERS,
                 dim_feedforward=DIM_FEEDFORWARD, dropout=DROPOUT):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="relu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x):
        return self.encoder(x)


class TransformerDecoderModule(nn.Module):
    def __init__(self, vocab_size, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_DECODER_LAYERS,
                 dim_feedforward=DIM_FEEDFORWARD, dropout=DROPOUT, pad_id=0, max_tgt_len=512):
        super().__init__()
        self.d_model = d_model
        self.tok_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout, max_len=max_tgt_len)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

    def causal_mask(self, size, device):
        return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, tgt_input, memory, tgt_key_padding_mask=None):
        tgt_mask = self.causal_mask(tgt_input.size(1), tgt_input.device)
        tgt_emb = self.tok_embedding(tgt_input) * math.sqrt(self.d_model)
        tgt_emb = self.pos_encoding(tgt_emb)
        return self.decoder(
            tgt=tgt_emb, memory=memory, tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )


class Sign2TextModel(nn.Module):
    def __init__(self, vocab_size, d_model=D_MODEL, nhead=N_HEAD,
                 num_encoder_layers=N_ENCODER_LAYERS, num_decoder_layers=N_DECODER_LAYERS,
                 dim_feedforward=DIM_FEEDFORWARD, dropout=DROPOUT, pad_id=0, max_tgt_len=512):
        super().__init__()
        self.encoder = TransformerEncoderModule(d_model, nhead, num_encoder_layers, dim_feedforward, dropout)
        self.decoder = TransformerDecoderModule(vocab_size, d_model, nhead, num_decoder_layers,
                                                 dim_feedforward, dropout, pad_id, max_tgt_len)
        self.vocab_projection = nn.Linear(d_model, vocab_size, bias=False)
        self.vocab_projection.weight = self.decoder.tok_embedding.weight
        nn.init.normal_(self.decoder.tok_embedding.weight, mean=0.0, std=d_model ** -0.5)

    def forward(self, encoder_embeddings, tgt_input, tgt_key_padding_mask=None):
        memory = self.encoder(encoder_embeddings)
        decoder_out = self.decoder(tgt_input, memory, tgt_key_padding_mask=tgt_key_padding_mask)
        return self.vocab_projection(decoder_out)


print(f"[CELL 6] Model classes defined: D_MODEL={D_MODEL}, layers={N_ENCODER_LAYERS}+{N_DECODER_LAYERS}, "
      f"heads={N_HEAD}, dropout={DROPOUT}, encoder_stride={ENCODER_STRIDE}.")
```

---

## Cell 7 — Instantiate Model, GPU Check, Smoke Test

```python
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device name: {torch.cuda.get_device_name(0)}")
    print(f"Device count: {torch.cuda.device_count()}")
else:
    print("No GPU detected. Go to Kaggle notebook Settings -> Accelerator -> "
          "select GPU T4 x2 (or P100), then Save, then re-run Cell 1 and this cell.")

assert torch.cuda.is_available() and device == "cuda", (
    "GPU not available or not selected. Enable a GPU accelerator in notebook Settings, "
    "then re-run Cell 1 (to recompute `device`) before proceeding."
)
print(f"\nUsing device: {device}")

encoder_input_block = EncoderInputBlock().to(device)
model = Sign2TextModel(
    vocab_size=VOCAB_SIZE, d_model=D_MODEL, nhead=N_HEAD,
    num_encoder_layers=N_ENCODER_LAYERS, num_decoder_layers=N_DECODER_LAYERS,
    dim_feedforward=DIM_FEEDFORWARD, dropout=DROPOUT, pad_id=PAD_ID, max_tgt_len=MAX_TGT_LEN,
).to(device)

n_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in encoder_input_block.parameters())
print(f"Total parameters: {n_params:,} (D_MODEL={D_MODEL}, {N_ENCODER_LAYERS}+{N_DECODER_LAYERS} layers, {N_HEAD} heads)")

model_on_gpu = all(p.is_cuda for p in model.parameters())
block_on_gpu = all(p.is_cuda for p in encoder_input_block.parameters())
print(f"model parameters on GPU: {model_on_gpu}")
print(f"encoder_input_block parameters on GPU: {block_on_gpu}")
assert model_on_gpu and block_on_gpu, "Model parameters did not move to GPU."

sample_batch = next(iter(train_loader))
keypoints_gpu = sample_batch["keypoints"].to(device)
tgt_input_gpu = sample_batch["tgt_input"].to(device)
tgt_pad_mask = (tgt_input_gpu == PAD_ID)

enc_input = encoder_input_block(keypoints_gpu)
print(f"\nEncoder input shape after stride={ENCODER_STRIDE}: {enc_input.shape} "
      f"(T should be ~{TARGET_FRAMES // ENCODER_STRIDE})")
logits = model(enc_input, tgt_input_gpu, tgt_key_padding_mask=tgt_pad_mask)

print(f"enc_input.is_cuda: {enc_input.is_cuda}")
print(f"logits.is_cuda: {logits.is_cuda}")
print(f"Logits shape: {logits.shape}  (expected (B, T_tgt, {VOCAB_SIZE}))")
assert logits.shape == (keypoints_gpu.size(0), tgt_input_gpu.size(1), VOCAB_SIZE)
print("\n[CELL 7] Smoke test passed. Model and data confirmed running on GPU.")
```

---

## Cell 7b — GFLOPs Estimate (Optional Diagnostic)

```python
!pip install -q thop
from thop import profile

class ProfilingWrapper(nn.Module):
    """Run this on a THROWAWAY copy of the model, never the one about to be trained --
    thop injects total_ops/total_params buffers that get swept into checkpoints."""
    def __init__(self, encoder_input_block, model):
        super().__init__()
        self.encoder_input_block = encoder_input_block
        self.model = model

    def forward(self, keypoints, tgt_input):
        tgt_pad_mask = (tgt_input == PAD_ID)
        enc_input = self.encoder_input_block(keypoints)
        return self.model(enc_input, tgt_input, tgt_key_padding_mask=tgt_pad_mask)

_profiling_encoder = EncoderInputBlock().to(device)
_profiling_model = Sign2TextModel(
    vocab_size=VOCAB_SIZE, d_model=D_MODEL, nhead=N_HEAD,
    num_encoder_layers=N_ENCODER_LAYERS, num_decoder_layers=N_DECODER_LAYERS,
    dim_feedforward=DIM_FEEDFORWARD, dropout=DROPOUT, pad_id=PAD_ID, max_tgt_len=MAX_TGT_LEN,
).to(device)
_profiling_encoder.load_state_dict(encoder_input_block.state_dict())
_profiling_model.load_state_dict(model.state_dict())

profiling_wrapper = ProfilingWrapper(_profiling_encoder, _profiling_model).to(device)
sample_batch = next(iter(train_loader))
sample_keypoints = sample_batch["keypoints"].to(device)
sample_tgt_input = sample_batch["tgt_input"].to(device)
B, T_tgt = sample_tgt_input.shape

macs, n_params = profile(profiling_wrapper, inputs=(sample_keypoints, sample_tgt_input), verbose=False)
gflops_measured = 2 * macs / 1e9

print("--- MEASURED (thop) ---")
print(f"Batch size: {B}, target length: {T_tgt}")
print(f"GFLOPs per batch: {gflops_measured:.4f}")
print(f"GFLOPs per sample: {gflops_measured / B:.4f}")
print("NOTE: thop under-counts nn.MultiheadAttention internals -- treat as a lower bound.")
```

---

## Cell 8 — Optimizer, Scheduler, Loss

```python
def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        progress = float(step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        progress = min(progress, 1.0)   # clamp so schedule never re-ascends past full decay
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


optimizer_params = list(model.parameters()) + list(encoder_input_block.parameters())
optimizer = torch.optim.AdamW(optimizer_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ceil (not floor) division -- Cell 9's grad-accumulation loop flushes a partial batch
# at the end of every epoch, so the true optimizer-step count rounds UP, not down
optimizer_steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS)
total_optimizer_steps = optimizer_steps_per_epoch * MAX_EPOCHS
scheduler = get_cosine_schedule_with_warmup(optimizer, WARMUP_STEPS_LITERAL, total_optimizer_steps)
print(f"Batches/epoch: {len(train_loader)}, optimizer steps/epoch: {optimizer_steps_per_epoch}, "
      f"total optimizer steps: {total_optimizer_steps}, warmup steps: {WARMUP_STEPS_LITERAL}")

criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=LABEL_SMOOTHING)


def compute_loss_and_metrics(model, encoder_input_block, batch):
    keypoints = batch["keypoints"].to(device, non_blocking=True)
    tgt_input = batch["tgt_input"].to(device, non_blocking=True)
    tgt_output = batch["tgt_output"].to(device, non_blocking=True)
    tgt_pad_mask = (tgt_input == PAD_ID)
    enc_input = encoder_input_block(keypoints)
    logits = model(enc_input, tgt_input, tgt_key_padding_mask=tgt_pad_mask)
    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))
    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        non_pad_mask = tgt_output != PAD_ID
        n_correct = ((preds == tgt_output) & non_pad_mask).sum().item()
        n_tokens = non_pad_mask.sum().item()
    return loss, n_correct, n_tokens

print("[CELL 8] Optimizer (AdamW), scheduler, loss defined. Gradient accumulation handled in Cell 9.")
```

---

## Cell 9 — Training Loop (Gradient Accumulation)

```python
import matplotlib.pyplot as plt

def train_model(model, encoder_input_block, train_loader, val_loader, optimizer, scheduler,
                 max_epochs, min_epochs, patience, grad_clip_norm, checkpoint_path,
                 accum_steps=GRAD_ACCUM_STEPS, use_amp=True):
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(max_epochs):
        model.train(); encoder_input_block.train()
        epoch_train_loss = 0.0
        train_correct, train_tokens = 0, 0
        optimizer.zero_grad(set_to_none=True)

        for i, batch in enumerate(train_loader):
            with torch.amp.autocast('cuda', enabled=use_amp):
                loss, n_correct, n_tokens = compute_loss_and_metrics(model, encoder_input_block, batch)
                loss_scaled = loss / accum_steps
            scaler.scale(loss_scaled).backward()

            if (i + 1) % accum_steps == 0 or (i + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(encoder_input_block.parameters()), max_norm=grad_clip_norm,
                )
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            epoch_train_loss += loss.item()
            train_correct += n_correct
            train_tokens += n_tokens

        train_losses.append(epoch_train_loss / len(train_loader))
        train_accs.append(train_correct / max(1, train_tokens))

        model.eval(); encoder_input_block.eval()
        epoch_val_loss = 0.0
        val_correct, val_tokens = 0, 0
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
            for batch in val_loader:
                loss, n_correct, n_tokens = compute_loss_and_metrics(model, encoder_input_block, batch)
                epoch_val_loss += loss.item()
                val_correct += n_correct
                val_tokens += n_tokens
        val_losses.append(epoch_val_loss / len(val_loader))
        val_accs.append(val_correct / max(1, val_tokens))

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1}/{max_epochs}: train_loss={train_losses[-1]:.4f}, train_acc={train_accs[-1]:.4f}, "
              f"val_loss={val_losses[-1]:.4f}, val_acc={val_accs[-1]:.4f}, lr={current_lr:.6f}")

        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "encoder_input_block_state_dict": encoder_input_block.state_dict(),
            }, checkpoint_path)
            print(f"  -> new best val_loss {best_val_loss:.4f}, checkpoint saved")
        else:
            patience_counter += 1

        if epoch + 1 >= min_epochs and patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}.")
            break

    best_epoch = int(np.argmin(val_losses)) + 1
    print(f"\n[CELL 9] Best val_loss {min(val_losses):.4f} at epoch {best_epoch}.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(train_losses, label="Train Loss"); axes[0].plot(val_losses, label="Val Loss")
    axes[0].axvline(best_epoch - 1, color="gray", linestyle="--", alpha=0.6)
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(train_accs, label="Train Acc"); axes[1].plot(val_accs, label="Val Acc")
    axes[1].axvline(best_epoch - 1, color="gray", linestyle="--", alpha=0.6)
    axes[1].set_ylim(0, 1); axes[1].set_title("Token Accuracy"); axes[1].legend(); axes[1].grid(True)
    plt.tight_layout(); plt.savefig("/kaggle/working/loss_and_accuracy_curves.png"); plt.show()

    return train_losses, val_losses, train_accs, val_accs


train_losses, val_losses, train_accs, val_accs = train_model(
    model, encoder_input_block, train_loader, val_loader, optimizer, scheduler,
    MAX_EPOCHS, MIN_EPOCHS, PATIENCE, GRAD_CLIP_NORM, CHECKPOINT_PATH,
)
```

---

## Cell 10 — Load Best Checkpoint

```python
encoder_input_block = EncoderInputBlock().to(device)
model = Sign2TextModel(
    vocab_size=VOCAB_SIZE, d_model=D_MODEL, nhead=N_HEAD,
    num_encoder_layers=N_ENCODER_LAYERS, num_decoder_layers=N_DECODER_LAYERS,
    dim_feedforward=DIM_FEEDFORWARD, dropout=DROPOUT, pad_id=PAD_ID, max_tgt_len=MAX_TGT_LEN,
).to(device)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
encoder_input_block.load_state_dict(checkpoint["encoder_input_block_state_dict"], strict=True)
model.eval(); encoder_input_block.eval()
print(f"[CELL 10] Loaded best checkpoint from {CHECKPOINT_PATH}")
```

---

## Cell 11 — Test Inference (Repetition-Blocked Greedy Decoding)

```python
def greedy_decode_no_repeat(model, encoder_input_block, keypoints, max_len=MAX_TGT_LEN,
                             bos_id=BOS_ID, eos_id=EOS_ID, pad_id=PAD_ID,
                             no_repeat_ngram_size=3, repetition_penalty=1.3, use_amp=True):
    model.eval(); encoder_input_block.eval()
    with torch.inference_mode(), torch.amp.autocast('cuda', enabled=use_amp):
        enc_input = encoder_input_block(keypoints)
        memory = model.encoder(enc_input)
        B = keypoints.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=keypoints.device)
        finished = torch.zeros(B, dtype=torch.bool, device=keypoints.device)

        for _ in range(max_len - 1):
            tgt_pad_mask = (ys == pad_id)
            dec_out = model.decoder(ys, memory, tgt_key_padding_mask=tgt_pad_mask)
            logits = model.vocab_projection(dec_out[:, -1, :])

            for b in range(B):
                for tok in set(ys[b].tolist()):
                    logits[b, tok] = logits[b, tok] / repetition_penalty if logits[b, tok] > 0 else logits[b, tok] * repetition_penalty

            if ys.size(1) >= no_repeat_ngram_size:
                for b in range(B):
                    seq = ys[b].tolist()
                    prefix = tuple(seq[-(no_repeat_ngram_size - 1):])
                    banned = {seq[s + no_repeat_ngram_size - 1] for s in range(len(seq) - no_repeat_ngram_size + 1)
                              if tuple(seq[s:s + no_repeat_ngram_size - 1]) == prefix}
                    for tok in banned:
                        logits[b, tok] = float("-inf")

            next_token = logits.argmax(dim=-1, keepdim=True)
            next_token = torch.where(finished.unsqueeze(1), torch.full_like(next_token, pad_id), next_token)
            ys = torch.cat([ys, next_token], dim=1)
            finished = finished | (next_token.squeeze(1) == eos_id)
            if finished.all():
                break
    return ys


hypotheses, references = [], []
for batch in test_loader:
    keypoints = batch["keypoints"].to(device, non_blocking=True)
    generated = greedy_decode_no_repeat(model, encoder_input_block, keypoints)
    for row in range(generated.size(0)):
        ids = generated[row].tolist()
        if EOS_ID in ids:
            ids = ids[:ids.index(EOS_ID) + 1]
        hypotheses.append(decode_ids(ids))
    references.extend(batch["sentences"])

print(f"[CELL 11] Generated {len(hypotheses)} hypotheses.")
for ref, hyp in list(zip(references, hypotheses))[:5]:
    print(f"  REF : {ref.strip().upper()}")
    print(f"  HYP : {hyp.strip()}\n")

pd.DataFrame({"reference": references, "hypothesis": hypotheses}).to_csv("/kaggle/working/test_predictions.csv", index=False)
print("Saved test predictions to /kaggle/working/test_predictions.csv")
```

---

## Cell 12 — BLEU Evaluation

```python
import sacrebleu

# hypotheses are always uppercase (tokenizer only ever saw uppercased text); references
# come from the raw CSV in mixed case. Normalize both before scoring, or matches
# silently zero out.
references_upper = [r.strip().upper() for r in references]
hypotheses_upper = [h.strip().upper() for h in hypotheses]

refs_for_sacrebleu = [references_upper]

bleu1 = sacrebleu.corpus_bleu(hypotheses_upper, refs_for_sacrebleu, max_ngram_order=1)
bleu2 = sacrebleu.corpus_bleu(hypotheses_upper, refs_for_sacrebleu, max_ngram_order=2)
bleu3 = sacrebleu.corpus_bleu(hypotheses_upper, refs_for_sacrebleu, max_ngram_order=3)
bleu4 = sacrebleu.corpus_bleu(hypotheses_upper, refs_for_sacrebleu, max_ngram_order=4)

print(f"[CELL 12] BLEU-1: {bleu1.score:.2f}")
print(f"[CELL 12] BLEU-2: {bleu2.score:.2f}")
print(f"[CELL 12] BLEU-3: {bleu3.score:.2f}")
print(f"[CELL 12] BLEU-4: {bleu4.score:.2f}")
print(f"\nRealistic target for this setup (from-scratch, keypoints-only, How2Sign-only): BLEU-4 in 1-5 range.")
```

---

**Run order:** Cell 1 → 2 → 3 → 4 → 5 → 6 → 7 → (7b optional) → 8 → 9 → 10 → 11 → 12, top to bottom, in one kernel session. This exact sequence produced BLEU-4 = 1.14 on the How2Sign test set.
