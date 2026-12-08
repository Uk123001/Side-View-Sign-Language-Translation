"""
MODEL 1 training script - dual-stream adaptive ST-GCN (A + learned B, joint + bone streams).
Everything except the encoder is identical to the Model 2 (v7) run:
optimizer, schedule, loss, batch size, early stopping, vocab, decoding.
Uses the GPU automatically (and both T4s via DataParallel when two are available).
Speed-ups: fp16 mixed precision (AMP), persistent/prefetching data workers, and a training time budget.
"""

import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from stgcn_lstm_model import STGCNSignTranslator, LHAND_START, RHAND_START, N_HAND
from prepare_data import (
    SLTDataset, load_transcripts, build_vocab, tokenize,
    compute_fixed_seq_len, load_keypoint_file,
)

# =============================================================================
# CONFIG - all training hyperparameters live here
# =============================================================================
TRAIN_NPY_DIR = "/kaggle/input/datasets/smileyjane/keypoints/train_keypoints_combined/train_keypoints_combined"
TRAIN_TRANSCRIPT_PATH = "/kaggle/input/datasets/smileyjane/transcriptions/how2sign_train (1).csv"

VAL_NPY_DIR = "/kaggle/input/datasets/smileyjane/keypoints/val_keypoints"
VAL_TRANSCRIPT_PATH = "/kaggle/input/datasets/smileyjane/transcriptions/how2sign_val (1).csv"

TEST_NPY_DIR = "/kaggle/input/datasets/smileyjane/keypoints/test_keypoints (1)"
TEST_TRANSCRIPT_PATH = "/kaggle/input/datasets/smileyjane/transcriptions/how2sign_test (1).csv"

VOCAB_PATH = "/kaggle/working/vocab.json"

# ---- Model 1 switches (ablation table) --------------------------------------
ADAPTIVE_GRAPH = True     # A + learned B
USE_BONE = True           # second (bone) stream
SHARE_B = False           # True: bone stream reuses joint stream's B (fewer params)
RUN_NAME = "model1_adaptive_bone"     # change per ablation run, e.g. "abl_fixed_joint_only"

OUTPUT_DIR = f"/kaggle/working/outputs_{RUN_NAME}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 64
NUM_EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
EARLY_STOP_PATIENCE = 10
GRAD_CLIP_NORM = 5.0
SCHEDULER_PATIENCE = 6
NUM_WORKERS = 4
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_DATAPARALLEL = True   # uses both T4s if the Kaggle session has 2 GPUs
AMP = True                # fp16 mixed precision (big speed-up on T4 tensor cores)
MAX_TRAIN_HOURS = 10.0    # stop training cleanly after this many hours, then run test evaluation

GEN_TEMPERATURE = 0.8
GEN_TOP_P = 0.9
GEN_REPETITION_PENALTY = 1.3

RUN_START = time.time()
torch.backends.cudnn.benchmark = True


def elapsed():
    return time.time() - RUN_START


def compute_encoder_mask(keypoints):
    return (keypoints.abs().sum(dim=(2, 3)) > 1e-5)


def build_datasets():
    print("Loading transcripts...")
    train_lookup = load_transcripts(TRAIN_TRANSCRIPT_PATH)
    val_lookup = load_transcripts(VAL_TRANSCRIPT_PATH)
    test_lookup = load_transcripts(TEST_TRANSCRIPT_PATH)

    if os.path.exists(VOCAB_PATH):
        with open(VOCAB_PATH) as f:
            vocab = json.load(f)
        print(f"Loaded existing vocab: {len(vocab)} words")
    else:
        vocab = build_vocab(train_lookup.values())
        with open(VOCAB_PATH, "w") as f:
            json.dump(vocab, f, indent=2)

    fixed_seq_len = compute_fixed_seq_len(TRAIN_NPY_DIR)

    train_ds = SLTDataset(TRAIN_NPY_DIR, train_lookup, vocab, fixed_seq_len)
    val_ds = SLTDataset(VAL_NPY_DIR, val_lookup, vocab, fixed_seq_len)
    test_ds = SLTDataset(TEST_NPY_DIR, test_lookup, vocab, fixed_seq_len)

    return train_ds, val_ds, test_ds, vocab


def token_accuracy(logits, targets, pad_idx=0):
    preds = logits.argmax(dim=-1)
    mask = targets != pad_idx
    correct = (preds == targets) & mask
    return correct.sum().item(), mask.sum().item()


def compute_bleu(predictions, references):
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    smoothie = SmoothingFunction().method4
    scores = {1: [], 2: [], 3: [], 4: []}
    for pred, ref in zip(predictions, references):
        pred_toks = tokenize(pred)
        ref_toks = [tokenize(ref)]
        if len(pred_toks) == 0:
            pred_toks = ["<empty>"]
        for n in (1, 2, 3, 4):
            weights = tuple(1.0 / n for _ in range(n))
            score = sentence_bleu(ref_toks, pred_toks, weights=weights, smoothing_function=smoothie)
            scores[n].append(score)
    return {f"BLEU-{n}": float(np.mean(v)) * 100 for n, v in scores.items()}


def word_edit_distance(ref_tokens, hyp_tokens):
    n, m = len(ref_tokens), len(hyp_tokens)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m]


def compute_wer(predictions, references):
    total_errors, total_words = 0, 0
    for pred, ref in zip(predictions, references):
        ref_toks = tokenize(ref)
        pred_toks = tokenize(pred)
        total_errors += word_edit_distance(ref_toks, pred_toks)
        total_words += max(len(ref_toks), 1)
    return total_errors / total_words


def output_diversity(predictions):
    if not predictions:
        return 0, 0
    return len(set(predictions)), len(predictions)


def evaluate_model_generation(model, dataloader, vocab, device=DEVICE, max_batches=None):
    model.eval()
    id_to_word = {v: k for k, v in vocab.items()}
    predictions = []
    references = []

    with torch.no_grad():
        for i, (keypoints, _, target_sentences) in enumerate(dataloader):
            if max_batches is not None and i >= max_batches:
                break
            keypoints = keypoints.to(device)
            mask = compute_encoder_mask(keypoints)

            generated_ids = model.generate(
                source_videos=keypoints,
                source_mask=mask,
                sos_idx=vocab["<bos>"],
                eos_idx=vocab["<eos>"],
                temperature=GEN_TEMPERATURE,
                top_p=GEN_TOP_P,
                repetition_penalty=GEN_REPETITION_PENALTY
            )

            for b in range(generated_ids.size(0)):
                tokens = []
                for token_id in generated_ids[b].tolist():
                    word = id_to_word.get(token_id, "<unk>")
                    if word == "<eos>":
                        break
                    if word not in ["<bos>", "<pad>"]:
                        tokens.append(word)
                predictions.append(" ".join(tokens))
                references.append(target_sentences[b])

    bleu_scores = compute_bleu(predictions, references)
    wer_score = compute_wer(predictions, references)
    unique_cnt, total_cnt = output_diversity(predictions)
    metrics = {**bleu_scores, "WER": wer_score, "unique_outputs": unique_cnt, "total_outputs": total_cnt}
    return metrics, predictions, references


# =============================================================================
# Occlusion analysis: does Model 1 help most on clips with many undetected hands?
# =============================================================================
def hand_missing_ratio(kp):
    """kp: (T, 195, 3) for the clip's true length. Fraction of hand-frames with no detection."""
    ok = np.abs(kp).sum(axis=(1, 2)) > 0
    if ok.sum() == 0:
        return 1.0
    kp = kp[ok]
    left = np.abs(kp[:, LHAND_START:LHAND_START + N_HAND]).sum(axis=(1, 2)) == 0
    right = np.abs(kp[:, RHAND_START:RHAND_START + N_HAND]).sum(axis=(1, 2)) == 0
    return float((left.mean() + right.mean()) / 2)


def occlusion_analysis(test_ds, preds, refs, n_buckets=3):
    ratios = []
    for fname, _ in test_ds.clip_names:
        kp = load_keypoint_file(os.path.join(test_ds.npy_dir, fname))
        ratios.append(hand_missing_ratio(kp))
    ratios = np.array(ratios)
    order = np.argsort(ratios)
    names = ["low_occlusion", "mid_occlusion", "high_occlusion"]
    out = {}
    for name, idx in zip(names, np.array_split(order, n_buckets)):
        sub = compute_bleu([preds[i] for i in idx], [refs[i] for i in idx])
        out[name] = {"n_clips": int(len(idx)),
                     "mean_hand_missing_ratio": float(ratios[idx].mean()), **sub}
        print(f"{name:>15}: n={len(idx):4d}  missing={ratios[idx].mean():.3f}  "
              f"BLEU-1={sub['BLEU-1']:.2f}  BLEU-4={sub['BLEU-4']:.2f}")
    return out


def save_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, history["train_loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="val")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss over epochs"); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=150, bbox_inches="tight"); plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, history["train_acc"], label="train")
    plt.plot(epochs, history["val_acc"], label="val")
    plt.xlabel("Epoch"); plt.ylabel("Token accuracy"); plt.title("Accuracy over epochs"); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_curve.png"), dpi=150, bbox_inches="tight"); plt.close()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"Device: {DEVICE} | GPUs visible: {torch.cuda.device_count()}")

    train_ds, val_ds, test_ds, vocab = build_datasets()
    loader_kw = dict(num_workers=NUM_WORKERS, pin_memory=True)
    if NUM_WORKERS > 0:
        loader_kw.update(persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    core = STGCNSignTranslator(
        vocab_size=len(vocab),
        adaptive=ADAPTIVE_GRAPH, use_bone=USE_BONE, share_B=SHARE_B,
    ).to(DEVICE)
    model = core
    if USE_DATAPARALLEL and DEVICE.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(core)
        print(f"DataParallel over {torch.cuda.device_count()} GPUs")

    params_count = sum(p.numel() for p in core.parameters() if p.requires_grad)
    print(f"Run: {RUN_NAME} | adaptive={ADAPTIVE_GRAPH} bone={USE_BONE} share_B={SHARE_B}")
    print(f"Model parameters initialized successfully: {params_count:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=vocab["<pad>"], label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=SCHEDULER_PATIENCE)

    scaler = torch.cuda.amp.GradScaler(enabled=(AMP and DEVICE.type == "cuda"))
    use_amp = AMP and DEVICE.type == "cuda"

    best_val_loss = float('inf')
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_path = os.path.join(OUTPUT_DIR, "best_model.pt")

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss, total_correct, total_tokens = 0.0, 0, 0

        for keypoints, targets, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}"):
            keypoints, targets = keypoints.to(DEVICE), targets.to(DEVICE)
            mask = compute_encoder_mask(keypoints)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(keypoints, mask, targets[:, :-1])
                loss = criterion(logits.reshape(-1, logits.size(-1)).float(), targets[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * keypoints.size(0)
            corr, toks = token_accuracy(logits, targets[:, 1:], pad_idx=vocab["<pad>"])
            total_correct += corr
            total_tokens += toks

        train_loss = total_loss / len(train_ds)
        train_acc = total_correct / max(total_tokens, 1)

        model.eval()
        val_loss_accum, val_correct, val_tokens = 0.0, 0, 0
        with torch.no_grad():
            for keypoints, targets, _ in val_loader:
                keypoints, targets = keypoints.to(DEVICE), targets.to(DEVICE)
                mask = compute_encoder_mask(keypoints)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(keypoints, mask, targets[:, :-1])
                loss = criterion(logits.reshape(-1, logits.size(-1)).float(), targets[:, 1:].reshape(-1))
                val_loss_accum += loss.item() * keypoints.size(0)
                corr, toks = token_accuracy(logits, targets[:, 1:], pad_idx=vocab["<pad>"])
                val_correct += corr
                val_tokens += toks

        val_loss = val_loss_accum / len(val_ds)
        val_acc = val_correct / max(val_tokens, 1)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"[Epoch {epoch}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Time: {elapsed()/60:.1f}m")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(core.state_dict(), best_path)
            print(f"New checkpoint saved with best validation loss: {best_val_loss:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(f"Early stopping hit at epoch {epoch}. Ending run optimization loop cleanly.")
                break

        if elapsed() / 3600 >= MAX_TRAIN_HOURS:
            print(f"Time budget of {MAX_TRAIN_HOURS} h reached after epoch {epoch}. Stopping training; best checkpoint is kept.")
            break

    with open(os.path.join(OUTPUT_DIR, "history.json"), "w") as f_hist:
        json.dump(history, f_hist, indent=2)
    save_curves(history)

    print("\n" + "=" * 50 + "\nCOMPUTING FINAL TEST GENERATION PERFORMANCE\n" + "=" * 50)
    if os.path.exists(best_path):
        core.load_state_dict(torch.load(best_path, map_location=DEVICE))

    torch.manual_seed(SEED)   # sampling-based decoding -> fixed seed for reproducible test numbers
    metrics, preds, refs = evaluate_model_generation(core, test_loader, vocab, device=DEVICE)

    print("\n--- FINAL TEST RESULTS ---")
    print(f"Parameters: {params_count:,}")
    print(f"TEST BLEU-1..4: [{metrics['BLEU-1']:.2f}, {metrics['BLEU-2']:.2f}, {metrics['BLEU-3']:.2f}, {metrics['BLEU-4']:.2f}]")
    print(f"TEST WER: {metrics['WER']:.4f}")
    print(f"TEST output diversity: {metrics['unique_outputs']} unique of {metrics['total_outputs']} "
          f"(ratio {metrics['unique_outputs']/metrics['total_outputs']:.4f})")

    print("\n--- OCCLUSION ANALYSIS (test clips bucketed by fraction of undetected hand frames) ---")
    occ = occlusion_analysis(test_ds, preds, refs)

    edges = core.encoder.learned_edges(block=-1, k=15)
    if edges:
        print("\n--- STRONGEST LEARNED CONNECTIONS (matrix B, last block) ---")
        for a, b, w, kind in edges:
            print(f"{a:>10} <-> {b:<10} w={w:+.4f}  ({kind})")

    with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w") as f_out:
        json.dump({"run": RUN_NAME, "params": params_count, **metrics,
                   "occlusion_buckets": occ,
                   "learned_edges": [list(e) for e in edges]}, f_out, indent=2)
    with open(os.path.join(OUTPUT_DIR, "test_predictions.txt"), "w") as f_pred:
        for r, p in zip(refs, preds):
            f_pred.write(f"REF: {r}\nPRED: {p}\n\n")

    print("\n--- SAMPLE TRANSLATIONS ---")
    for j in range(min(5, len(preds))):
        print(f"REF: {refs[j]}")
        print(f"PRED: {preds[j]}\n")

    print(f"All outputs saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()