"""挑今晚的晶圓（只在建置時跑一次）。讀原專案的測試集預測與標籤，輸出：
  night/tonight.csv、night/maps.npz   ← agent 工具會讀（沒有標籤、沒有 CNN 預測，工具自己重跑 CNN）
  data/history_lots.csv               ← 其他測試 lot 的 CNN 判定（只有 lot 與 pred，當歷史基準）
  private/answer_key.csv              ← 正確標籤，工具不讀，結束後揭曉才用
用法：python setup/select_tonight.py <原專案 artifacts 資料夾>"""
import os, sys
import numpy as np, pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "../wrs_clone/artifacts"
SEED = 20261225
d = pd.read_csv(os.path.join(SRC, "predictions.csv"))
maps = np.load(os.path.join(SRC, "maps.npz"))["maps"]
d["row"] = np.arange(len(d)); d["ok"] = d.label == d.pred
g = d.groupby("lot")
s = pd.DataFrame({
    "n": g.size(), "acc": g.ok.mean(),
    "defect": g.label.apply(lambda x: (x != "none").mean()), "pdefect": g.pred.apply(lambda x: (x != "none").mean()),
    "low": g.conf.apply(lambda x: (x < 0.9).sum()),
    "hiwrong": g[["conf", "ok"]].apply(lambda x: ((x.conf >= 0.9) & ~x.ok).sum()),
    "topn": g.label.apply(lambda x: x[x != "none"].value_counts().iloc[0] if (x != "none").any() else 0),
    "nf": g.pred.apply(lambda x: (x == "Near-full").sum()),
})
s = s[s.n >= 20]
rng = np.random.default_rng(SEED)
pick = lambda c: rng.choice(sorted(c.index))
crit = {
    "normal":  s[(s.defect == 0) & (s.pdefect == 0) & (s.low == 0)],
    "anomaly": s[(s.topn >= 15) & (s.acc >= 0.95) & (s.low <= 5)],
    "hard":    s[(s.low >= 5) & (s.hiwrong >= 1) & (s.acc <= 0.85)],
    "nearfull": s[(s.nf >= 1) & (s.low >= 2)],
}
print({k: len(v) for k, v in crit.items()})
chosen = {}
for k, c in crit.items():
    lot = pick(c.drop(index=list(chosen.values()), errors="ignore"))
    chosen[k] = lot
print("chosen (kind → lot):", chosen)
order = list(chosen.values()); rng.shuffle(order)          # 打亂順序，lot 清單不透露哪批是哪種
night = d[d.lot.isin(order)].copy()
night["lot"] = pd.Categorical(night.lot, order); night = night.sort_values(["lot", "wafer_index"]); night["lot"] = night.lot.astype(str)
os.makedirs("night", exist_ok=True); os.makedirs("private", exist_ok=True)
night[["wafer_id", "lot", "wafer_index", "die_size"]].to_csv("night/tonight.csv", index=False)
np.savez_compressed("night/maps.npz", maps=maps[night.row.to_numpy()])
night[["wafer_id", "lot", "label"]].assign(kind=night.lot.map({v: k for k, v in chosen.items()})).to_csv("private/answer_key.csv", index=False)
d[~d.lot.isin(order)][["lot", "pred"]].to_csv("data/history_lots.csv", index=False)
print(f"tonight: {len(night)} wafers in {len(order)} lots:", order)
