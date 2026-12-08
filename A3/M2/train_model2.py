r"""
train_model2.py  -  train Model 2 (ST-GCN + Pyramidal LSTM + attention) on How2Sign
keypoints, using the same Data directory layout as run_model2_demo.py.

Keep these three files together in  ...\Assignment 3\ :
    Model_2.py            (the model)
    run_model2_demo.py    (keypoint preprocessing + vocab, imported here so
                           training and inference use IDENTICAL inputs)
    train_model2.py       (this file)

    Assignment 3\Data\Keypoint Extraction\frame_counts\frame_counts_{train,val,test}.csv
                                         \{train,val,test}_keypoints\*.npz
    Assignment 3\Data\Translations\how2sign_{train,val,test}.csv

NO clip is dropped and NO frame is truncated: every clip with a .npz is used at full
length.  Long clips are handled by length-bucketed batching (smaller batches), see
--max-batch-frames.

Usage (from the Assignment 3 folder):

    pip install torch pandas matplotlib sacrebleu rouge-score

    python train_model2.py                           # defaults: ALL clips of train/val/test, 50 epochs
    python train_model2.py --train-size 1500 --val-size 300   # use subsets instead
    python train_model2.py --batch-size 4            # if you run out of GPU memory
    python train_model2.py --max-batch-frames 1200   # smaller batches for long clips (CUDA OOM)
    python train_model2.py --epochs 2 --train-size 64 --val-size 32 --test-size 32   # smoke test
    python train_model2.py --no-resume               # ignore an existing checkpoint

Outputs go to  Assignment 3\outputs_model2\ :
    model2_checkpoint.pt        resumable, written every epoch (auto-resume on re-run)
    model2_best.pt              best weights by val BLEU-4 (+ vocab); use with
                                  python run_model2_demo.py --ckpt outputs_model2\model2_best.pt
    model2_history.csv          per-epoch train/val loss, val BLEU-4, LR
    model2_metrics_val_test.csv final BLEU-1..4, ROUGE-L, loss on val and test
    model2_sample_test_translations.txt
    plot_A_loss_curve.png  plot_B_lr_schedule.png  plot_C_val_bleu4.png
"""

import os
import sys
import time
import copy
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import sacrebleu
except ImportError:
    os.system(f'"{sys.executable}" -m pip install -q sacrebleu')
    import sacrebleu
try:
    from rouge_score import rouge_scorer
    _rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
except ImportError:
    _rouge = None
    print("[info] rouge-score not installed -> ROUGE-L will be skipped "
          "(pip install rouge-score)")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from Model_2 import STGCNPyramidalSignTranslator, lengths_to_mask          # noqa: E402
from run_model2_demo import (tokenize, join_key, npz_to_nodes,      # noqa: E402
                             load_translations, load_frame_counts,
                             build_vocab, KP_ROOT, MAX_TGT_LEN)

PAD_ID, SOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3


# =============================================================================
# Data
# =============================================================================
def index_npz_files(split):
    """stem -> full path for every .npz under  <split>_keypoints  (handles nesting)."""
    root = os.path.join(KP_ROOT, f"{split}_keypoints")
    files = {}
    for dirpath, _, names in os.walk(root):
        for n in names:
            if n.endswith(".npz"):
                files[os.path.splitext(n)[0]] = os.path.join(dirpath, n)
    return files


def _npz_frames(path):
    with np.load(path) as d:
        return int(d["pose"].shape[0])


def build_split_index(split, subset_size, seed, min_frames):
    """
    Every translation row that has a keypoint .npz on disk is used - nothing is dropped
    for being short, long, or missing from frame_counts (lengths are then read from the
    .npz).  min_frames=0 keeps everything.  subset_size=0 -> ALL clips.
    A clip can only be skipped if it truly has no .npz file (nothing to feed the model).
    """
    tr = load_translations(split)
    fc = load_frame_counts(split)
    if tr is None:
        sys.exit(f"Missing how2sign_{split}.csv under Data\\Translations")
    files = index_npz_files(split)
    if not files:
        sys.exit(f"No .npz files found in {os.path.join(KP_ROOT, split + '_keypoints')}")

    tr = tr.drop_duplicates("key").copy()
    tr["SENTENCE"] = tr["SENTENCE"].fillna("").astype(str)
    key2stem = {join_key(stem): stem for stem in files}
    n_rows = len(tr)
    tr["stem"] = tr["key"].map(key2stem)
    df = tr.dropna(subset=["stem"]).copy()
    df["path"] = df["stem"].map(files)

    lens = dict(zip(fc["key"], fc["sampled_frame_count"])) if fc is not None else {}
    df["n_frames"] = df["key"].map(lens)
    miss = df["n_frames"].isna()
    if miss.any():
        print(f"[{split}] reading frame counts from {int(miss.sum())} .npz files (not in frame_counts csv) ...")
        df.loc[miss, "n_frames"] = df.loc[miss, "path"].apply(_npz_frames)
    df["n_frames"] = df["n_frames"].astype(int)
    if min_frames > 0:
        df = df[df["n_frames"] >= min_frames]

    print(f"[{split}] translation rows: {n_rows} | with .npz on disk (USED): {len(df)} | "
          f"rows without any .npz: {n_rows - int(tr['stem'].notna().sum())} | "
          f"frames: min {int(df['n_frames'].min())}, max {int(df['n_frames'].max())} (no truncation)")
    if len(df) == 0:
        sys.exit(f"[{split}] no usable clips - check that file names match between the CSV and the .npz files.")
    if subset_size and len(df) > subset_size:
        df = df.sample(n=subset_size, random_state=seed)
    return df.reset_index(drop=True)


def encode_sentence(vocab, sentence):
    ids = [vocab.stoi.get(t, UNK_ID) for t in tokenize(sentence)][: MAX_TGT_LEN - 2]
    return [SOS_ID] + ids + [EOS_ID]


class KeypointDataset(Dataset):
    def __init__(self, df, vocab):
        self.df, self.vocab = df, vocab

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        try:
            nodes, _ = npz_to_nodes(r["path"])                 # (T, 195, 3), full length
        except Exception as e:
            raise RuntimeError(f"failed to load {r['path']}: {e}") from e
        if nodes.shape[0] == 0:
            nodes = np.zeros((1,) + nodes.shape[1:], dtype=np.float32)
        return {
            "src": torch.from_numpy(nodes.astype(np.float32)),
            "tgt": torch.tensor(encode_sentence(self.vocab, str(r["SENTENCE"])), dtype=torch.long),
            "sentence": str(r["SENTENCE"]),
            "clip": r["stem"],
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



def make_loader(ds, batch_size, shuffle, max_frames, workers, device):
    sampler = LengthBucketBatchSampler(ds.df["n_frames"].values, batch_size, max_frames, shuffle)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=device.type == "cuda")


def collate(batch):
    B = len(batch)
    T = max(b["src"].shape[0] for b in batch)
    L = max(b["tgt"].shape[0] for b in batch)
    src = torch.zeros(B, T, *batch[0]["src"].shape[1:])
    tgt = torch.full((B, L), PAD_ID, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    for i, b in enumerate(batch):
        t = b["src"].shape[0]
        src[i, :t] = b["src"]
        tgt[i, : b["tgt"].shape[0]] = b["tgt"]
        lens[i] = t
    return {"src": src, "src_len": lens, "tgt": tgt,
            "sentences": [b["sentence"] for b in batch], "clips": [b["clip"] for b in batch]}


# =============================================================================
# Metrics / evaluation
# =============================================================================
def corpus_metrics(hyps, refs):
    hyps = [h if h.strip() else "<empty>" for h in hyps]
    m = {}
    for n in (1, 2, 3, 4):
        m[f"bleu{n}"] = sacrebleu.BLEU(max_ngram_order=n, effective_order=True) \
            .corpus_score(hyps, [refs]).score
    if _rouge is not None:
        m["rougeL"] = 100.0 * sum(_rouge.score(r, h)["rougeL"].fmeasure
                                  for r, h in zip(refs, hyps)) / max(len(refs), 1)
    return m


def tf_loss(model, batch, criterion, device, scaler_ctx=None):
    """Teacher-forced loss.  Decoder input = tgt[:, :-1], target = tgt[:, 1:]."""
    src = batch["src"].to(device, non_blocking=True)
    tgt = batch["tgt"].to(device, non_blocking=True)
    mask = lengths_to_mask(batch["src_len"].to(device), src.size(1))
    logits = model(src, mask, tgt[:, :-1])
    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
    n_tok = int((tgt[:, 1:] != PAD_ID).sum())
    return loss, n_tok


@torch.no_grad()
def evaluate(model, loader, criterion, device, vocab, gen_len, rep_penalty, amp=False):
    """Val/test: teacher-forced loss + generated-text BLEU/ROUGE.
    Generation is near-greedy (temperature ~0) so validation BLEU is stable
    epoch to epoch; the repetition penalty is kept as in the model's own strategy."""
    model.eval()
    tot, ntok = 0.0, 0
    hyps, refs, clips = [], [], []
    for batch in loader:
        with torch.autocast("cuda", enabled=amp):
            loss, n = tf_loss(model, batch, criterion, device)
        tot += loss.item() * n
        ntok += n
        src = batch["src"].to(device)
        mask = lengths_to_mask(batch["src_len"].to(device), src.size(1))
        # generation stays in fp32: logits / 1e-5 would overflow in fp16
        out = model.generate(src, mask, sos_idx=SOS_ID, eos_idx=EOS_ID, max_len=gen_len,
                             temperature=1e-5, top_p=1.0, repetition_penalty=rep_penalty)
        hyps += [vocab.decode(o.tolist()) for o in out]
        refs += batch["sentences"]
        clips += batch["clips"]
    m = corpus_metrics(hyps, refs)
    m["loss"] = tot / max(ntok, 1)
    return m, list(zip(clips, refs, hyps))


# =============================================================================
# Training
# =============================================================================
def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, clip_norm,
                    epoch, epochs, amp, log_every=10):
    model.train()
    tot, ntok, t0 = 0.0, 0, time.time()
    nb = len(loader)
    for i, batch in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp):
            loss, n = tf_loss(model, batch, criterion, device)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(optimizer)
        scaler.update()
        tot += loss.item() * n
        ntok += n
        if i % log_every == 0 or i == nb:
            print(f"  [Epoch {epoch:03d}/{epochs:03d}] batch {i:04d}/~{nb:04d} | "
                  f"loss {loss.item():.4f} | avg {tot / max(ntok, 1):.4f} | "
                  f"{time.time() - t0:.0f}s", end="\r", flush=True)
    print()
    return tot / max(ntok, 1)


def plot_curves(h, best_epoch, out_dir):
    ep = range(1, len(h["train_loss"]) + 1)
    for fname, ys, ylabel, title in [
        ("plot_A_loss_curve.png", [("Train", h["train_loss"]), ("Val", h["val_loss"])],
         "Cross-entropy loss", "Model 2: train vs val loss"),
        ("plot_B_lr_schedule.png", [("LR", h["lr"])], "Learning rate", "Model 2: LR schedule"),
        ("plot_C_val_bleu4.png", [("Val BLEU-4", h["val_bleu4"])], "BLEU-4", "Model 2: val BLEU-4"),
    ]:
        plt.figure(figsize=(7, 4.5))
        for lab, y in ys:
            plt.plot(ep, y, marker="o", markersize=3, linewidth=2, label=lab)
        if best_epoch > 0 and fname != "plot_B_lr_schedule.png":
            plt.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch {best_epoch}")
        plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.title(title)
        plt.grid(True, linestyle=":", alpha=0.6); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close()


def main():
    ap = argparse.ArgumentParser(description="Train Model 2 (ST-GCN + Pyramidal LSTM)")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "outputs_model2"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8,
                    help="ST-GCN on 195 nodes is memory hungry; lower this if you hit OOM")
    ap.add_argument("--train-size", type=int, default=0, help="0 = all train clips")
    ap.add_argument("--val-size", type=int, default=0, help="0 = all val clips")
    ap.add_argument("--test-size", type=int, default=0, help="0 = all test clips")
    ap.add_argument("--min-frames", type=int, default=0, help="0 = keep every clip (default)")
    ap.add_argument("--max-batch-frames", type=int, default=0,
                    help="cap on (longest clip x clips in batch); 0 = batch-size x 300. Long clips get "
                         "smaller batches instead of being truncated. Lower it if you hit CUDA OOM")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--lr-patience", type=int, default=3)
    ap.add_argument("--patience", type=int, default=10, help="early-stopping patience (val BLEU-4)")
    ap.add_argument("--gen-len", type=int, default=60)
    ap.add_argument("--rep-penalty", type=float, default=1.3)
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (Windows: try 2-4)")
    ap.add_argument("--amp", action="store_true", help="mixed precision (CUDA only, saves memory)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device(a.device)
    amp = a.amp and device.type == "cuda"
    os.makedirs(a.out_dir, exist_ok=True)
    if device.type == "cpu":
        print("[warn] training on CPU - the 195-node ST-GCN will be very slow. Use a GPU if you can.")

    # ---------------- data ----------------
    vocab = build_vocab()                      # from full train CSV (same as the demo script)
    train_df = build_split_index("train", a.train_size, a.seed, a.min_frames)
    val_df = build_split_index("val", a.val_size, a.seed, a.min_frames)
    test_df = build_split_index("test", a.test_size, a.seed, a.min_frames)

    max_frames = a.max_batch_frames or a.batch_size * 300
    train_loader = make_loader(KeypointDataset(train_df, vocab), a.batch_size, True, max_frames, a.workers, device)
    val_loader = make_loader(KeypointDataset(val_df, vocab), a.batch_size, False, max_frames, a.workers, device)
    test_loader = make_loader(KeypointDataset(test_df, vocab), a.batch_size, False, max_frames, a.workers, device)

    # ---------------- model ----------------
    model = STGCNPyramidalSignTranslator(vocab_size=len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model 2 | params {n_params/1e6:.2f}M | vocab {len(vocab)} | device {device} | amp {amp}")
    print(f"clips: train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | "
          f"batch {a.batch_size}\n")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=a.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.98),
                                 weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=a.lr_factor, patience=a.lr_patience)
    scaler = make_scaler(amp)

    history = {"train_loss": [], "val_loss": [], "val_bleu4": [], "lr": []}
    best_bleu, best_epoch, best_state, bad = -1.0, -1, None, 0
    start = 1

    ckpt_path = os.path.join(a.out_dir, "model2_checkpoint.pt")
    if os.path.exists(ckpt_path) and not a.no_resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        history, best_bleu = ck["history"], ck["best_bleu4"]
        best_epoch, bad, start = ck["best_epoch"], ck["patience_ctr"], ck["epoch"] + 1
        best_path = os.path.join(a.out_dir, "model2_best.pt")
        best_state = (torch.load(best_path, map_location=device)["model_state"]
                      if os.path.exists(best_path) else copy.deepcopy(model.state_dict()))
        print(f"Resuming from epoch {start} (best val BLEU-4 {best_bleu:.2f} @ epoch {best_epoch})")

    # ---------------- train ----------------
    for epoch in range(start, a.epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device,
                                  a.grad_clip, epoch, a.epochs, amp)
        vm, _ = evaluate(model, val_loader, criterion, device, vocab, a.gen_len, a.rep_penalty, amp)
        scheduler.step(vm["bleu4"])

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vm["loss"])
        history["val_bleu4"].append(vm["bleu4"])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        improved = vm["bleu4"] > best_bleu
        if improved:
            best_bleu, best_epoch, bad = vm["bleu4"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model_state": best_state, "vocab": vocab.itos,
                        "epoch": epoch, "val_bleu4": best_bleu},
                       os.path.join(a.out_dir, "model2_best.pt"))
        else:
            bad += 1

        print(f"[Epoch {epoch:03d}/{a.epochs:03d}] train {tr_loss:.4f} | val {vm['loss']:.4f} | "
              f"val BLEU-4 {vm['bleu4']:.2f} | LR {optimizer.param_groups[0]['lr']:.2e} | "
              f"{time.time() - t0:.0f}s{'  *best*' if improved else ''}")

        torch.save({"epoch": epoch, "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "history": history, "best_bleu4": best_bleu, "best_epoch": best_epoch,
                    "patience_ctr": bad, "args": vars(a)},
                   ckpt_path)
        pd.DataFrame(history).rename_axis("epoch0").to_csv(
            os.path.join(a.out_dir, "model2_history.csv"))

        if bad >= a.patience:
            print(f"Early stopping: no val BLEU-4 improvement for {a.patience} epochs.")
            break

    if history["train_loss"]:
        plot_curves(history, best_epoch, a.out_dir)

    # ---------------- final evaluation with the best weights ----------------
    if best_state is not None:
        model.load_state_dict(best_state)
    print("\nFinal evaluation with best weights ...")
    vm, _ = evaluate(model, val_loader, criterion, device, vocab, a.gen_len, a.rep_penalty, amp)
    tm, samples = evaluate(model, test_loader, criterion, device, vocab, a.gen_len, a.rep_penalty, amp)
    res = pd.DataFrame({"val": vm, "test": tm}).T
    res.to_csv(os.path.join(a.out_dir, "model2_metrics_val_test.csv"))
    print(res.round(3).to_string())

    with open(os.path.join(a.out_dir, "model2_sample_test_translations.txt"), "w", encoding="utf-8") as f:
        for clip, ref, hyp in random.Random(0).sample(samples, min(50, len(samples))):
            f.write(f"{clip}\n  REF : {ref}\n  HYP : {hyp}\n\n")
    print(f"\nAll outputs saved in {a.out_dir}")
    print(f"Try it:  python run_model2_demo.py --ckpt \"{os.path.join(a.out_dir, 'model2_best.pt')}\"")


if __name__ == "__main__":
    main()
