"""AI 夜班：從 WM-811K 訓練集（依 artifacts/lot_split.csv 的 train lot）每類抽樣，存成 ref_bank.npz 給 find_similar 用。
只讀 data/LSWMD.pkl，不改任何既有檔案。輸出：ref_bank.npz、ref_bank_done.txt"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
from safe_load import load

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
PER_CLASS, IMG, SEED = 200, 64, 20261225

def first_str(x):
    a = np.asarray(x, dtype=object).ravel()
    return str(a[0]) if a.size else None

def resize_nn(m, s=IMG):  # 和訓練 notebook 相同的最近鄰縮放
    m = np.asarray(m); h, w = m.shape
    return m[(np.arange(s) * h / s).astype(int)][:, (np.arange(s) * w / s).astype(int)].astype(np.uint8)

t = time.time()
df = load(os.path.join(HERE, "data", "LSWMD.pkl"))
print(f"loaded {len(df):,} wafers in {time.time()-t:.0f}s", flush=True)
df["label"] = df["failureType"].map(first_str)
df["lot"] = df["lotName"].astype(str)
train_lots = set(pd.read_csv(os.path.join(HERE, "artifacts", "lot_split.csv")).query("split == 'train'")["lot"])
lab = df[df["label"].isin(CLASSES) & df["lot"].isin(train_lots)]
print("train labeled:", len(lab), lab["label"].value_counts().to_dict(), flush=True)
rng = np.random.default_rng(SEED)
picked = []
for c in CLASSES:
    idx = lab.index[lab["label"] == c].to_numpy()
    picked.extend(rng.choice(idx, size=min(PER_CLASS, len(idx)), replace=False))
sub = lab.loc[picked]
maps = np.stack([resize_nn(m) for m in sub["waferMap"]])
ids = [f"{l}-W{int(w):02d}" for l, w in zip(sub["lot"], sub["waferIndex"])]
np.savez_compressed(os.path.join(HERE, "ref_bank.npz"), maps=maps, labels=np.array(sub["label"].tolist()),
                    wafer_id=np.array(ids), lot=np.array(sub["lot"].tolist()))
msg = f"OK ref_bank.npz {maps.shape} " + str(pd.Series(sub['label']).value_counts().to_dict())
print(msg); open(os.path.join(HERE, "ref_bank_done.txt"), "w", encoding="utf-8").write(msg + "\n")
