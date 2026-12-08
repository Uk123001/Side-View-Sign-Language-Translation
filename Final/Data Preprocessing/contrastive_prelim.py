"""contrastive_prelim.py -- short, time-budgeted experiment to pick the Stage 8 hyper-parameters (lambda_token, lambda_sentence, tau)
that all six attention experiments will share.

HOW TO RUN  (in the notebook, AFTER the cells that define SLTEncoder etc. -- i.e. after Stage 6 -- have been executed)
    %run -i contrastive_prelim.py          # -i = use the notebook's namespace (SLTEncoder, ROOT, DEVICE, ...)
  or paste the whole file into one cell.

WHAT IT DOES (default: 8 runs, ~30 min on one GPU, everything printed + saved)
    phase 1   baseline (lambda=0) seed 0, baseline seed 1 (= noise floor), and a 2x2 grid lambda_token x lambda_sentence at tau=0.1
    phase 2   best lambda pair re-run with the other temperatures (tau grid)
    Every run sees the SAME init seed and the SAME batch order, so runs are paired comparisons.
    Selection metric = validation token-level NLL (cross-entropy only, no contrastive term, no label smoothing -> comparable across
    lambdas).  Also logged: sentence retrieval R@1 on the val pool (sanity check that the contrastive heads learn) and greedy BLEU-4
    (logged only: after a few hundred steps BLEU is ~0 and carries no signal).

WHAT YOU MAY HAVE TO CHANGE: the Stage 7 decoder / Stage 8 loss below are a compact REFERENCE implementation.  If your team already has
    its own, replace PrelimSLT.decode / compute_losses -- but then everyone must use the same loss definition, otherwise the selected
    lambda/tau do not transfer.  The block between the two '#### SHARED' markers is what the 3 people should copy verbatim.
Output: contrastive_prelim_results.csv, contrastive_hparams.json  (+ a paste-ready block printed at the end).
"""
import json, math, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# ====================================================== SETTINGS ======================================================
CFG = dict(
    autorun=True,
    budget_min=70,                 # total wall-clock budget (data loading + calibration + all runs + evaluation)
    labels={"train": r"D:\DL\how2sign_train.csv",
            "val":   r"D:\DL\how2sign_val.csv"},
    n_train_pool=1000,             # random subset of train clips held in RAM (~165 KB each); runs draw batches from it
    n_val_pool=300,                # random subset of VALIDATION clips used for scoring (never test!)
    n_bleu=96,                     # val clips decoded for the (log-only) BLEU-4
    batch_size=16,                 # !! must equal the batch size of the final experiments: InfoNCE depends on it
    max_frames=128,                # clips longer than this are sampled uniformly (proxy only; faster than 200)
    max_tgt=48,                    # max target tokens (incl. EOS)
    lr=3e-4, weight_decay=0.01,    # lowered from 1e-3: 1e-3 produced NaN losses (proxy only)
    warmup_frac=0.05, clip=1.0, label_smoothing=0.1,
    d_c=128,                       # width of the contrastive space (fixed, not tuned)
    heads=4, dec_dropout=0.2,
    lambdas=(0.1, 0.5),            # grid for BOTH lambda_token and lambda_sentence (full 2x2 grid)
    tau_phase1=0.1,
    taus=(0.05, 0.1, 0.2),         # phase 2 tries every tau in here that was not already used in phase 1
    seed=0, noise_seed=1,
    min_noise=0.01,                # floor for the seed-noise estimate (a single pair of seeds can agree by luck)
    out_dir=".",
)
RESULT_CSV, RESULT_JSON = "contrastive_prelim_results.csv", "contrastive_hparams.json"


# ====================================================== TOKENIZER ======================================================
class WordTokenizer:
    """fallback only. If your notebook already defines TOKENIZER (your WordPiece/SentencePiece wrapper) it is used instead.
    Required API: encode(str)->list[int] (no special tokens), decode(list[int])->str, vocab_size, pad_id, bos_id, eos_id."""
    def __init__(self, texts, max_vocab=4000):
        import re, collections
        self.rx = re.compile(r"[a-z0-9']+|[^\sa-z0-9']")
        cnt = collections.Counter(w for t in texts for w in self.rx.findall(t.lower()))
        self.itos = ["<pad>", "<s>", "</s>", "<unk>"] + [w for w, _ in cnt.most_common(max_vocab - 4)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = 0, 1, 2, 3
        self.vocab_size = len(self.itos)

    def encode(self, t):
        return [self.stoi.get(w, 3) for w in self.rx.findall(t.lower())]

    def decode(self, ids):
        return " ".join(self.itos[i] for i in ids if i > 3)


# ====================================================== DATA (kept in RAM) ======================================================
def preload(split, n, seed):
    labels = load_labels(CFG["labels"][split])
    ds = SLTKeypointFeatureDataset(ROOT / f"{split}_kp65_clean", stage_dir(split, "s3_cnn"), labels,
                                   CFG["max_frames"], VIDEO_ASPECT, INTERP_GAP, USE_Z)
    ds.files = [p for p in ds.files if labels.get(clip_key(p.stem))]            # only clips that have a sentence
    random.Random(seed).shuffle(ds.files)                                        # random (not alphabetical) subset
    ds.files = ds.files[:n]
    dl = DataLoader(ds, batch_size=None, shuffle=False, num_workers=NUM_WORKERS)
    items = [dict(kp=it["kp"].half(), feats=it["feats"].half(), text=it["text"], clip=it["clip"])
             for it in tqdm(dl, total=len(ds), desc=f"load {split}")]
    print(f"[{split}] {len(items)} clips in RAM | mean T' {np.mean([len(i['kp']) for i in items]):.0f}")
    return items


def attach_tokens(items, tok):
    for it in items:
        it["ids"] = tok.encode(it["text"])[:CFG["max_tgt"] - 1]                  # leave room for EOS
    return [it for it in items if len(it["ids"]) > 0]


def make_batch(items, idxs, tok):
    sel = [items[i] for i in idxs]
    B, lengths = len(sel), torch.tensor([len(s["kp"]) for s in sel])
    T, L = int(lengths.max()), max(len(s["ids"]) for s in sel) + 1
    kp, feats = torch.zeros(B, T, N_KP, N_CH), torch.zeros(B, T, CNN_DIM)
    tin, tout = torch.full((B, L), tok.pad_id), torch.full((B, L), tok.pad_id)
    for j, s in enumerate(sel):
        n, ids = len(s["kp"]), s["ids"]
        kp[j, :n], feats[j, :n] = s["kp"].float(), s["feats"].float()
        tin[j, :len(ids) + 1] = torch.tensor([tok.bos_id] + ids)
        tout[j, :len(ids) + 1] = torch.tensor(ids + [tok.eos_id])
    ntok = torch.tensor([len(s["ids"]) for s in sel])                             # real tokens, without BOS/EOS
    return dict(kp=kp.to(DEVICE), feats=feats.to(DEVICE), lengths=lengths.to(DEVICE),
                tin=tin.to(DEVICE), tout=tout.to(DEVICE), ntok=ntok.to(DEVICE))


# ============================================ SHARED (copy verbatim to the team) ============================================
#### SHARED: model heads + Stage 8 losses ###################################################################################
class PrelimSLT(nn.Module):
    """Stages 3-6 (your SLTEncoder) + reference Stage 7 decoder (LSTM + multi-head cross attention) + Stage 8 projection heads."""
    def __init__(self, vocab, pad_id, d=D_MODEL, dc=CFG["d_c"], heads=CFG["heads"], dropout=CFG["dec_dropout"]):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = SLTEncoder()
        self.emb = nn.Embedding(vocab, d, padding_idx=pad_id)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(d, d, LSTM_LAYERS, batch_first=True, dropout=dropout if LSTM_LAYERS > 1 else 0.0)
        self.attn = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.Tanh(), nn.Dropout(dropout), nn.Linear(d, vocab))
        self.v_tok, self.t_tok = nn.Linear(d, dc), nn.Linear(d, dc)               # token-level heads (frame / token -> dc)
        self.v_sent = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, dc))   # sentence-level heads
        self.t_sent = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, dc))

    def decode(self, tin, enc, state=None):                                      # tin (B,L) -> logits (B,L,V), new state
        o, st = self.lstm(self.drop(self.emb(tin)), (enc["h"], enc["c"]) if state is None else state)
        ctx, _ = self.attn(o, enc["memory"], enc["memory"], key_padding_mask=~enc["mask"], need_weights=False)
        return self.out(torch.cat([o, ctx], dim=-1)), st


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


def compute_losses(model, batch, lam_tok, lam_sent, tau, label_smoothing):
    """L = CE + lambda_token * L_token + lambda_sentence * L_sentence   (as in the Stage 8 box of the architecture figure)."""
    enc = model.encoder(batch["feats"], batch["kp"], batch["lengths"])
    logits, _ = model.decode(batch["tin"], enc)
    ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), batch["tout"].reshape(-1),
                         ignore_index=model.pad_id, label_smoothing=label_smoothing)
    zero = ce.new_zeros(())
    l_tok = l_sent = zero
    if lam_tok > 0 or lam_sent > 0:
        with torch.autocast(device_type=DEVICE.type, enabled=False):              # contrastive part in fp32
            if lam_sent > 0:
                v, t, _ = sentence_embeddings(model, enc, batch)
                l_sent = sentence_nce(v, t, tau)
            if lam_tok > 0:
                tm = (torch.arange(batch["tout"].size(1), device=DEVICE)[None] < batch["ntok"][:, None]).float()
                vt = F.normalize(model.v_tok(enc["fused"].float()), dim=-1)
                tt = F.normalize(model.t_tok(model.emb(batch["tout"])), dim=-1)
                l_tok = token_nce(vt, enc["mask"], tt, tm, tau)
    return dict(total=ce + lam_tok * l_tok + lam_sent * l_sent, ce=ce, tok=l_tok, sent=l_sent)
#### END SHARED ############################################################################################################


# ====================================================== EVALUATION ======================================================
@torch.no_grad()
def greedy_decode(model, batch, tok, max_len):
    enc = model.encoder(batch["feats"], batch["kp"], batch["lengths"])
    B = batch["kp"].size(0)
    cur, state, outs = torch.full((B, 1), tok.bos_id, device=DEVICE), None, []
    done = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    for _ in range(max_len):
        logits, state = model.decode(cur, enc, state)
        nxt = logits[:, -1].argmax(-1)
        outs.append(nxt)
        done |= nxt == tok.eos_id
        cur = nxt[:, None]
        if bool(done.all()):
            break
    res = []
    for row in torch.stack(outs, 1).tolist():
        res.append(row[:row.index(tok.eos_id)] if tok.eos_id in row else row)
    return res


@torch.no_grad()
def evaluate(model, items, tok, with_bleu=True, bs=64):
    model.eval()
    nll, ntok, V_, T_ = 0.0, 0, [], []
    for i in range(0, len(items), bs):
        b = make_batch(items, range(i, min(i + bs, len(items))), tok)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=False):   # fp32 eval: avoids fp16 overflow -> NaN
            enc = model.encoder(b["feats"], b["kp"], b["lengths"])
            logits, _ = model.decode(b["tin"], enc)
            v, t, _ = sentence_embeddings(model, enc, b)
        if i == 0:                                                                # NaN diagnostic (first eval batch only)
            print(f"  [eval check] NaN in encoder fused: {bool(torch.isnan(enc['fused']).any())} | "
                  f"NaN in logits: {bool(torch.isnan(logits).any())}", flush=True)
        nll += float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), b["tout"].reshape(-1),
                                     ignore_index=tok.pad_id, reduction="sum"))
        ntok += int((b["tout"] != tok.pad_id).sum())
        V_.append(v.float()); T_.append(t.float())
    v, t = torch.cat(V_), torch.cat(T_)
    sim, ar = v @ t.T, torch.arange(len(v), device=v.device)
    res = dict(val_ce=nll / ntok, val_ppl=math.exp(min(nll / ntok, 20)),
               r1_v2t=float((sim.argmax(1) == ar).float().mean()), r1_t2v=float((sim.argmax(0) == ar).float().mean()),
               bleu4=float("nan"))
    if with_bleu:
        try:
            import sacrebleu
            sub, hyps = items[:CFG["n_bleu"]], []
            for i in range(0, len(sub), bs):
                b = make_batch(sub, range(i, min(i + bs, len(sub))), tok)
                with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=False):
                    hyps += [tok.decode(h) for h in greedy_decode(model, b, tok, CFG["max_tgt"])]
            res["bleu4"] = sacrebleu.corpus_bleu(hyps, [[s["text"] for s in sub]], lowercase=True).score
        except ImportError:
            pass                                                                  # pip install sacrebleu  (BLEU is log-only)
    model.train()
    return res


# ====================================================== TRAINING ======================================================
def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def train_run(name, lam_tok, lam_sent, tau, steps, seed, train_items, val_items, tok, with_bleu=True):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = PrelimSLT(tok.vocab_size, tok.pad_id).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    warm = max(1, int(CFG["warmup_frac"] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    B, n = CFG["batch_size"], len(train_items)
    rs = np.random.RandomState(seed)                                              # same seed -> same batch order in every config
    order = np.concatenate([rs.permutation(n) for _ in range(math.ceil(steps * B / n))])
    hist, t0 = [], time.time()
    model.train()
    for s in range(steps):
        batch = make_batch(train_items, order[s * B:(s + 1) * B], tok)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            out = compute_losses(model, batch, lam_tok, lam_sent, tau, CFG["label_smoothing"])
        scaler.scale(out["total"]).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"])
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        hist.append([float(out["ce"]), float(out["tok"]), float(out["sent"])])
        if (s + 1) % 50 == 0 or s == steps - 1:
            h = np.mean(hist[-50:], 0)
            print(f"  [{name}] step {s + 1}/{steps}  ce {h[0]:.3f}  tok {h[1]:.3f}  sent {h[2]:.3f}  ({time.time() - t0:.0f}s)", end="\r", flush=True)
    sync()
    ev = evaluate(model, val_items, tok, with_bleu)
    h = np.mean(hist[-50:], 0)
    row = dict(name=name, lam_tok=lam_tok, lam_sent=lam_sent, tau=tau, seed=seed, steps=steps,
               train_ce=h[0], train_tok=h[1], train_sent=h[2], **ev, minutes=(time.time() - t0) / 60)
    print(f"\n  [{name}] val_ce {ev['val_ce']:.4f} | ppl {ev['val_ppl']:.1f} | R@1 v2t {ev['r1_v2t']:.3f} t2v {ev['r1_t2v']:.3f}"
          f" | bleu4 {ev['bleu4']:.2f} | {row['minutes']:.1f} min")
    del model, opt
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return row


def calibrate(train_items, val_items, tok, n_warm=3, n_time=12):
    """seconds per training step of the most expensive config (both contrastive losses on) + seconds per evaluation."""
    torch.manual_seed(0)
    model = PrelimSLT(tok.vocab_size, tok.pad_id).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    B, ts = CFG["batch_size"], []
    model.train()
    for s in range(n_warm + n_time):
        sync(); t0 = time.time()
        batch = make_batch(train_items, np.random.randint(0, len(train_items), B), tok)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            out = compute_losses(model, batch, 0.1, 0.1, 0.1, 0.0)
        scaler.scale(out["total"]).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        sync()
        if s >= n_warm:
            ts.append(time.time() - t0)
    sync(); t0 = time.time()
    evaluate(model, val_items, tok, with_bleu=True)
    sync(); ev_s = time.time() - t0
    del model, opt
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return float(np.median(ts)), ev_s


# ====================================================== MAIN ======================================================
def main():
    t_start = time.time()
    tok = globals().get("TOKENIZER")
    if tok is None:
        tok = WordTokenizer(list(load_labels(CFG["labels"]["train"]).values()))
        print(f"no TOKENIZER found -> using the fallback word tokenizer (vocab {tok.vocab_size}). "
              f"For the final runs use the team's real tokenizer here too.")
    train_items = attach_tokens(preload("train", CFG["n_train_pool"], CFG["seed"]), tok)
    val_items = attach_tokens(preload("val", CFG["n_val_pool"], CFG["seed"]), tok)

    sec_step, ev_s = calibrate(train_items, val_items, tok)
    lams, tau1, taus = CFG["lambdas"], CFG["tau_phase1"], [t for t in CFG["taus"] if t != CFG["tau_phase1"]]
    n_runs = 2 + len(lams) ** 2 + len(taus)
    remaining = CFG["budget_min"] * 60 - (time.time() - t_start)
    per_run = 0.92 * remaining / n_runs
    steps = int((per_run - ev_s - 8) / sec_step)
    print(f"\ncalibration: {sec_step:.3f} s/step (both contrastive losses on), eval {ev_s:.0f}s | {n_runs} runs x {steps} steps "
          f"x batch {CFG['batch_size']} = {steps * CFG['batch_size']} clips/run ({steps * CFG['batch_size'] / len(train_items):.1f} passes "
          f"over the {len(train_items)}-clip pool) | planned total {(time.time() - t_start) / 60 + n_runs * (steps * sec_step + ev_s) / 60:.0f} min")
    if steps < 150:
        print("WARNING: <150 steps per run -> the comparison will be mostly noise. Raise budget_min, lower max_frames, or drop grid points.")
    steps = max(steps, 20)

    rows, run = [], lambda *a, **k: rows.append(train_run(*a, steps=steps, train_items=train_items, val_items=val_items, tok=tok, **k)) or rows[-1]
    print("\n=== phase 1: baseline, noise floor, lambda grid ===")
    b0 = run("base_s0", 0.0, 0.0, tau1, seed=CFG["seed"])
    b1 = run("base_s1", 0.0, 0.0, tau1, seed=CFG["noise_seed"])
    grid = [run(f"lt{a}_ls{b}_tau{tau1}", a, b, tau1, seed=CFG["seed"]) for a in lams for b in lams]
    best1 = min(grid, key=lambda r: r["val_ce"])
    print(f"\n=== phase 2: temperature at lambda_token={best1['lam_tok']}, lambda_sentence={best1['lam_sent']} ===")
    tau_runs = [run(f"lt{best1['lam_tok']}_ls{best1['lam_sent']}_tau{t}", best1["lam_tok"], best1["lam_sent"], t, seed=CFG["seed"])
                for t in taus]

    df = pd.DataFrame(rows)
    df.to_csv(Path(CFG["out_dir"]) / RESULT_CSV, index=False)
    cand = pd.DataFrame(grid + tau_runs)
    best = cand.sort_values("val_ce").iloc[0]
    noise = max(abs(b0["val_ce"] - b1["val_ce"]), CFG["min_noise"])
    gain = b0["val_ce"] - best["val_ce"]
    confident = bool(gain > noise)
    chance = 1.0 / len(val_items)
    print("\n" + "=" * 100 + "\nRESULTS (sorted by val_ce, lower = better)")
    print(df.sort_values("val_ce")[["name", "lam_tok", "lam_sent", "tau", "val_ce", "val_ppl", "r1_v2t", "r1_t2v", "bleu4", "train_ce", "minutes"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nbaseline val_ce: seed0 {b0['val_ce']:.4f} | seed1 {b1['val_ce']:.4f} -> noise floor ~{noise:.4f}")
    print(f"best contrastive run: {best['name']}  val_ce {best['val_ce']:.4f}  (gain over paired baseline {gain:+.4f})")
    print(f"retrieval chance level R@1 = {chance:.4f}; best run reaches v2t {best['r1_v2t']:.3f} / t2v {best['r1_t2v']:.3f}")
    if max(best["r1_v2t"], best["r1_t2v"]) < 5 * chance:
        print("WARNING: R@1 is near chance -> the contrastive heads barely learned in this budget; check the loss code before trusting the sweep.")
    if confident:
        sel = dict(lambda_token=float(best["lam_tok"]), lambda_sentence=float(best["lam_sent"]), tau=float(best["tau"]))
        print("VERDICT: the best setting beats the baseline by more than the seed noise -> use it.")
    else:
        sel = dict(lambda_token=float(min(lams)), lambda_sentence=float(min(lams)), tau=float(tau1))
        print("VERDICT: no setting beats the baseline by more than the seed noise at this budget. The differences are NOT reliable;\n"
              f"         falling back to the conservative defaults {sel}. State this when you share the values.")
    out = dict(selected=sel, confident_gain_over_noise=confident,
               best_by_val_ce=dict(lambda_token=float(best["lam_tok"]), lambda_sentence=float(best["lam_sent"]), tau=float(best["tau"])),
               val_ce=dict(baseline_seed0=b0["val_ce"], baseline_seed1=b1["val_ce"], best=float(best["val_ce"]), noise_floor=noise),
               frozen_for_all_experiments=dict(
                   batch_size=CFG["batch_size"], contrastive_dim=CFG["d_c"], decoder_heads=CFG["heads"],
                   label_smoothing=CFG["label_smoothing"],
                   loss="CE + lambda_token*L_token + lambda_sentence*L_sentence",
                   L_token="InfoNCE over the batch; score(token,video)=max over frames of cos(token emb, frame emb); fused features",
                   L_sentence="symmetric InfoNCE; mean-pooled fused frames vs mean-pooled target-token embeddings",
                   tokenizer=type(tok).__name__, vocab_size=tok.vocab_size),
               search=dict(steps_per_run=steps, n_train_pool=len(train_items), n_val_pool=len(val_items),
                           lr=CFG["lr"], minutes=(time.time() - t_start) / 60))
    (Path(CFG["out_dir"]) / RESULT_JSON).write_text(json.dumps(out, indent=2))
    print(f"\nsaved {RESULT_CSV}, {RESULT_JSON} | total {(time.time() - t_start) / 60:.1f} min")
    print("\n----- paste this to the team -----")
    print(f"LAMBDA_TOKEN    = {sel['lambda_token']}\nLAMBDA_SENTENCE = {sel['lambda_sentence']}\nTAU             = {sel['tau']}")
    print(f"(batch size {CFG['batch_size']}, contrastive dim {CFG['d_c']}, same loss code, tokenizer {type(tok).__name__}; "
          f"selected on val NLL in a {steps}-step proxy, gain over noise: {confident})")
    return df, out


if CFG["autorun"]:
    results_df, results_json = main()