"""slt_data.py -- Stage 1 + Stage 2 data code (65 landmarks).  Shared by the notebook and by DataLoader worker
processes (on Windows, worker processes can only import classes that live in a module, not in a notebook cell)."""
import os
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# ----------------------------------------------------------------------------------------------------------------
# 65-landmark layout (identical to extract_keypoints_65.py)
#   0-22 pose (upper body + head) | 23-43 left hand (21) | 44-64 right hand (21)
# ----------------------------------------------------------------------------------------------------------------
N_POSE, N_HAND = 23, 21
N_KP = N_POSE + 2 * N_HAND                       # 65
L_HAND0, R_HAND0 = N_POSE, N_POSE + N_HAND       # 23, 44  (index of each hand's wrist)
NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 0, 11, 12, 15, 16
N_CH = 8                                         # x y z | vx vy vz | mask | confidence
assert N_KP == 65

POSE_EDGES = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (3, 7), (6, 8), (0, 9), (0, 10), (9, 10),   # head
              (7, 11), (8, 12), (11, 12),                                                                    # ears-shoulders
              (11, 13), (13, 15), (12, 14), (14, 16),                                                        # arms
              (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20)]                # pose hands
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
EDGES = (POSE_EDGES
         + [(a + L_HAND0, b + L_HAND0) for a, b in HAND_EDGES]
         + [(a + R_HAND0, b + R_HAND0) for a, b in HAND_EDGES]
         + [(L_WRIST, L_HAND0), (R_WRIST, R_HAND0)])          # link each hand skeleton to its pose wrist


def bfs_hops(edges=EDGES, root=NOSE, n=N_KP):
    """hop distance from `root` and BFS-tree parent of every node (parent[root] = root)."""
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    dist, parent = [-1] * n, list(range(n))
    dist[root], queue = 0, [root]
    for u in queue:
        for v in adj[u]:
            if dist[v] < 0:
                dist[v], parent[v] = dist[u] + 1, u
                queue.append(v)
    assert min(dist) >= 0, "skeleton graph is not connected"
    return np.array(dist), np.array(parent)


def build_adjacency(edges=EDGES, root=NOSE):
    """ST-GCN spatial partitioning -> A (3, 65, 65), parent (65,).
    subset 0 = self + same-distance neighbours, 1 = neighbour closer to the root -> node, 2 = farther -> node.
    A[k, u, v] = message from u to v, normalised over the sources u."""
    dist, parent = bfs_hops(edges, root)
    A = np.zeros((3, N_KP, N_KP), np.float32)
    A[0] = np.eye(N_KP)
    for a, b in edges:
        for u, v in ((a, b), (b, a)):
            k = 0 if dist[u] == dist[v] else (1 if dist[u] < dist[v] else 2)
            A[k, u, v] = 1.0
    A = A / np.maximum(A.sum(axis=1, keepdims=True), 1e-6)
    return A, parent


# ----------------------------------------------------------------------------------------------------------------
# Stage 2: occlusion-aware keypoint processing
# ----------------------------------------------------------------------------------------------------------------
def load_npz(path):
    """-> kp (T,65,3) raw | present (T,65) bool | vis (T,65) float | frame_indices (T,) | meta dict"""
    d = np.load(path)
    kp = np.concatenate([d["pose"], d["hand_left"], d["hand_right"]], axis=1).astype(np.float32)
    present = np.abs(kp).sum(-1) > 0
    vis = np.concatenate([d["pose_visibility"], np.ones((len(kp), 2 * N_HAND), np.float32)], axis=1) * present
    meta = dict(fps=float(d["fps"]), video_frames=int(d["video_frames"]), stride=int(d["stride"]))
    return kp, present, vis.astype(np.float32), d["frame_indices"], meta


def fill_short_gaps(xyz, present, sl, max_gap):
    """linearly interpolate one hand (landmark slice `sl`) across gaps of <= max_gap frames that have a detection on
    both sides. Edits xyz in place; returns bool (T,) of the frames that were filled."""
    T, has = len(xyz), present[:, sl.start]
    filled, t = np.zeros(T, bool), 0
    while t < T:
        if has[t]:
            t += 1
            continue
        s = t
        while t < T and not has[t]:
            t += 1
        e = t                                           # missing frames are [s, e)
        if s > 0 and e < T and (e - s) <= max_gap:
            a, b = xyz[s - 1, sl].copy(), xyz[e, sl].copy()
            for k, f in enumerate(range(s, e), 1):
                w = k / (e - s + 1)
                xyz[f, sl] = (1 - w) * a + w * b
            filled[s:e] = True
    return filled


def fill_nearest(arr, ok):
    """forward-fill (then back-fill) rows of arr where ok is False."""
    idx = np.maximum.accumulate(np.where(ok, np.arange(len(ok)), 0))
    out = arr[idx]
    first = int(np.argmax(ok))
    out[:first] = arr[first]
    return out


def process_keypoints(kp, present, vis, aspect=16 / 9, interp_gap=3, use_z=True):
    """raw landmarks -> (T, 65, 8) float32 = [x y z | vx vy vz | mask | confidence], plus the scale that was used.
      * x (and z) are multiplied by the frame aspect ratio so that x and y have the same unit (MediaPipe gives both
        normalised to the frame, which is not isotropic for a 16:9 video);
      * centre   = mid-shoulder point of each frame;
      * scale    = per-clip median distance nose -> mid-shoulder. (In a 90-degree side view the two shoulders overlap,
        so the usual 'shoulder width' collapses to a few pixels and cannot be used as scale.)
      * missing landmarks are 0 with mask 0; short hand gaps (<= interp_gap frames) are interpolated, mask 1, conf 0.5
      * velocity = coordinate difference to the previous kept frame (0 when either frame is missing)."""
    T = len(kp)
    kp, present, conf = kp.copy(), present.copy(), vis.copy()
    kp[..., [0, 2]] *= aspect
    if interp_gap > 0:
        for h0 in (L_HAND0, R_HAND0):
            sl = slice(h0, h0 + N_HAND)
            filled = fill_short_gaps(kp, present, sl, interp_gap)
            if filled.any():
                present[np.ix_(filled, np.arange(h0, h0 + N_HAND))] = True
                conf[np.ix_(filled, np.arange(h0, h0 + N_HAND))] = 0.5

    pose_ok = present[:, NOSE] & present[:, L_SHOULDER] & present[:, R_SHOULDER]
    if not pose_ok.any():
        return np.zeros((T, N_KP, N_CH), np.float32), 1.0
    mid = 0.5 * (kp[:, L_SHOULDER] + kp[:, R_SHOULDER])
    ref = fill_nearest(mid, pose_ok)
    scale = max(float(np.median(np.linalg.norm((kp[:, NOSE, :2] - mid[:, :2])[pose_ok], axis=1))), 1e-3)

    xyz = (kp - ref[:, None]) / scale
    if not use_z:
        xyz[..., 2] = 0.0
    xyz *= present[..., None]
    vel = np.zeros_like(xyz)
    both = present[1:] & present[:-1]
    vel[1:] = (xyz[1:] - xyz[:-1]) * both[..., None]
    out = np.concatenate([xyz, vel, present[..., None].astype(np.float32), (conf * present)[..., None]], axis=-1)
    return out.astype(np.float32), scale


# ----------------------------------------------------------------------------------------------------------------
# labels (optional) -- How2Sign csv: tab separated, columns SENTENCE_NAME and SENTENCE
# ----------------------------------------------------------------------------------------------------------------
def clip_key(name):
    """'abc_12-5-rgb_side' / 'abc_12-5-rgb_front' -> 'abc_12-5'"""
    name = Path(str(name)).stem
    return name.rsplit("-rgb_", 1)[0] if "-rgb_" in name else name


def load_labels(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path, sep="\t")
    return {clip_key(n): str(s) for n, s in zip(df["SENTENCE_NAME"], df["SENTENCE"])}


# ----------------------------------------------------------------------------------------------------------------
# Stage 1 (RGB branch): decode exactly the retained frames of a clip
# ----------------------------------------------------------------------------------------------------------------
def read_video_frames(video_bytes, n_frames, stride, hw, tmp_dir=None):
    """decode frames 0, stride, 2*stride, ... (n_frames of them), resized to hw=(H,W) -> RGB uint8 (n, H, W, 3)."""
    H, W = hw
    fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=tmp_dir)
    frames, i = [], 0
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(video_bytes)
        cap = cv2.VideoCapture(tmp)
        while len(frames) < n_frames:
            if i % stride == 0:
                ok, fr = cap.read()
                if not ok:
                    break
                fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            elif not cap.grab():
                break
            i += 1
        cap.release()
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return np.stack(frames) if frames else np.zeros((0, H, W, 3), np.uint8)


class VideoFrameDataset(Dataset):
    """one item = one clip: (frames uint8 (T',H,W,3), out_path, n_missing). T' comes from the keypoint file's
    frame_indices, so RGB frames and keypoints are synchronised by construction. Use with batch_size=None."""

    def __init__(self, zip_path, items, hw):
        self.zip_path, self.items, self.hw, self._zf = zip_path, items, hw, None   # items: (member, npz_path, out_path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        member, npz_path, out_path = self.items[i]
        d = np.load(npz_path)
        n, stride = len(d["frame_indices"]), int(d["stride"])
        if self._zf is None:                                        # opened lazily, once per worker process
            self._zf = zipfile.ZipFile(self.zip_path)
        frames = read_video_frames(self._zf.read(member), n, stride, self.hw)
        missing = n - len(frames)
        if missing > 0:                                             # video shorter than expected: repeat last frame
            pad = frames[-1:] if len(frames) else np.zeros((1, *self.hw, 3), np.uint8)
            frames = np.concatenate([frames, np.repeat(pad, missing, 0)])
        return torch.from_numpy(frames), out_path, missing


# ----------------------------------------------------------------------------------------------------------------
# training-time dataset: keypoints (Stage 2) + cached ResNet-18 features (Stage 3)
# ----------------------------------------------------------------------------------------------------------------
class SLTKeypointFeatureDataset(Dataset):
    def __init__(self, kp_dir, feat_dir=None, labels=None, max_frames=200, aspect=16 / 9, interp_gap=3,
                 use_z=True, limit=0):
        files = sorted(p for p in Path(kp_dir).glob("*.npz") if not p.name.endswith(".tmp.npz"))
        self.feat_dir = Path(feat_dir) if feat_dir else None
        if self.feat_dir is not None:
            files = [p for p in files if (self.feat_dir / (p.stem + ".npy")).exists()]
        self.files = files[:limit] if limit else files
        self.labels, self.max_frames = labels or {}, max_frames
        self.aspect, self.interp_gap, self.use_z = aspect, interp_gap, use_z

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        kp, present, vis, _, _ = load_npz(path)
        x, _ = process_keypoints(kp, present, vis, self.aspect, self.interp_gap, self.use_z)
        feats = np.load(self.feat_dir / (path.stem + ".npy")) if self.feat_dir is not None else None
        if feats is not None and len(feats) != len(x):
            n = min(len(feats), len(x))
            x, feats = x[:n], feats[:n]
        if len(x) > self.max_frames:                                # keep the whole sentence: sample uniformly
            sel = np.linspace(0, len(x) - 1, self.max_frames).round().astype(int)
            x = x[sel]
            feats = feats[sel] if feats is not None else None
        return dict(kp=torch.from_numpy(x),
                    feats=None if feats is None else torch.from_numpy(feats),
                    clip=path.stem, text=self.labels.get(clip_key(path.stem), ""))


def collate_fn(batch):
    B, T = len(batch), max(len(b["kp"]) for b in batch)
    kp = torch.zeros(B, T, N_KP, N_CH)
    has_feats = batch[0]["feats"] is not None
    feats = torch.zeros(B, T, batch[0]["feats"].shape[-1]) if has_feats else None
    lengths = torch.tensor([len(b["kp"]) for b in batch], dtype=torch.long)
    for j, b in enumerate(batch):
        kp[j, :len(b["kp"])] = b["kp"]
        if has_feats:
            feats[j, :len(b["feats"])] = b["feats"].float()
    return dict(kp=kp, feats=feats, lengths=lengths, clips=[b["clip"] for b in batch], texts=[b["text"] for b in batch])


class Stage2Dataset(Dataset):
    """item = (clip, processed keypoints (T',65,8) float32, frame_indices int32, scale) -- use with batch_size=None."""

    def __init__(self, files, aspect=16 / 9, interp_gap=3, use_z=True):
        self.files, self.aspect, self.interp_gap, self.use_z = list(files), aspect, interp_gap, use_z

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        kp, present, vis, fidx, _ = load_npz(self.files[i])
        x, scale = process_keypoints(kp, present, vis, self.aspect, self.interp_gap, self.use_z)
        return self.files[i].stem, torch.from_numpy(x), torch.from_numpy(fidx.astype(np.int32)), float(scale)
