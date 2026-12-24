"""AI 夜班的工具（命令列呼叫，輸出 JSON；第二階段的網頁也直接 import 這些函式）。

  python agent_tools.py list_lots
  python agent_tools.py inspect_wafer  --wafer lot123-W05
  python agent_tools.py inspect_lot    --lot lot123
  python agent_tools.py find_similar   --wafer lot123-W05 [--k 5]
  python agent_tools.py record_decision --target lot123 --decision 擋貨 --reason "..." --by 主管 --quote "主管原話"
  python agent_tools.py write_handover [--notes "..."]

規則：
- 這些工具不讀正確標籤（private/ 資料夾裡的檔案）。今晚晶圓的判定都是現場用 ONNX 模型重跑。
- 異常提示：同類缺陷 ≥3 片且 ≥20%、過半判有缺陷、出現 Near-full。
- 分流沿用原專案：校正後信心 ≥ 0.90 才可自動放行；CNN 判 Near-full 一律交給人。
- record_decision 只能記錄主管明確說出的決定，必須附上主管原話。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model")
NIGHT = os.path.join(HERE, "night")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(NIGHT, "out")

META = json.load(open(os.path.join(MODEL, "meta.json"), encoding="utf-8"))
CLASSES = META["classes"]
T = float(META["temperature"])
TAU = 0.90                      # 原專案工作站預設門檻
FORCE_REVIEW = ("Near-full",)   # 原專案規則：判 Near-full 一律送人工
NONE = "none"
DECISIONS = ("放行", "擋貨", "再查")

# 原專案 core.py 的「可能原因方向」（WM-811K 沒有機台紀錄，只能當方向，不能當結論）
POSSIBLE_CAUSE = {
    "Center": "薄膜沉積／CMP 中心區均勻性",
    "Donut": "沉積或熱製程的環狀不均",
    "Edge-Ring": "蝕刻、清洗、邊緣曝光等邊緣相關製程",
    "Edge-Loc": "邊緣局部：夾具、搬運接觸",
    "Loc": "局部污染、微粒",
    "Random": "環境潔淨度、微粒",
    "Scratch": "晶圓搬運、CMP 刮傷",
    "Near-full": "整片失效：製程或測試機台異常",
}
PALETTE = np.array([[246, 246, 246], [170, 210, 190], [214, 54, 54]], np.uint8)

_cache: dict = {}


# ---------- 基礎 ----------
def _tonight():
    if "tonight" not in _cache:
        df = pd.read_csv(os.path.join(NIGHT, "tonight.csv"))
        maps = np.load(os.path.join(NIGHT, "maps.npz"))["maps"]
        assert len(df) == len(maps)
        df["row"] = np.arange(len(df))
        _cache["tonight"] = (df, maps)
    return _cache["tonight"]


def _session():
    if "sess" not in _cache:
        import onnxruntime as ort
        _cache["sess"] = ort.InferenceSession(os.path.join(MODEL, "wafer_cnn.onnx"), providers=["CPUExecutionProvider"])
        _cache["W"] = np.load(os.path.join(MODEL, "cam_weights.npy"))
    return _cache["sess"], _cache["W"]


def _run_cnn(maps64: np.ndarray):
    """回傳 (校正後機率 [n,9], 特徵圖 [n,128,8,8])。和原專案 app.py 的 infer() 相同算法。"""
    sess, _ = _session()
    probs, feats = [], []
    for i in range(0, len(maps64), 256):
        m = maps64[i:i + 256]
        x = np.stack([(m >= 1), (m == 2)], 1).astype(np.float32)
        logits, feat = sess.run(None, {"x": x})
        z = logits / T
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        probs.append(p); feats.append(feat)
    return np.concatenate(probs), np.concatenate(feats)


def _night_preds():
    if "preds" not in _cache:
        df, maps = _tonight()
        p, f = _run_cnn(maps)
        _cache["preds"] = (p, f)
    return _cache["preds"]


def _route(pred: str, conf: float):
    if pred in FORCE_REVIEW:
        return "交給人", f"判為 {pred}，依規則一律交給人"
    if conf < TAU:
        return "交給人", f"信心 {conf:.2f} 低於門檻 {TAU:.2f}"
    return "可自動放行", f"信心 {conf:.2f} ≥ 門檻 {TAU:.2f}"


def _row(wafer_id: str):
    df, _ = _tonight()
    hit = df.index[df.wafer_id == wafer_id]
    if not len(hit):
        raise ValueError(f"今晚沒有這片晶圓：{wafer_id}")
    return int(hit[0])


def _wafer_img(m: np.ndarray, px: int = 256) -> Image.Image:
    return Image.fromarray(PALETTE[np.clip(m, 0, 2)]).resize((px, px), Image.NEAREST)


def _cam(feat: np.ndarray, k: int) -> np.ndarray:
    _, W = _session()
    c = np.maximum(np.tensordot(W[k], feat, 1), 0)
    c = np.asarray(Image.fromarray((c / (c.max() + 1e-9) * 255).astype(np.uint8)).resize((64, 64), Image.BILINEAR)) / 255.0
    return c


def _cam_img(m: np.ndarray, cam: np.ndarray, px: int = 256) -> Image.Image:
    stops = np.array([[40, 60, 160], [60, 200, 200], [250, 220, 60], [230, 40, 40]], float)
    t = np.clip(cam, 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2); f = (t - i)[..., None]
    heat = stops[i] * (1 - f) + stops[i + 1] * f
    base = PALETTE[np.clip(m, 0, 2)].astype(float)
    a = (np.clip(cam * 1.2, 0, 0.85) * (m >= 1))[..., None]
    return Image.fromarray((base * (1 - a) + heat * a).astype(np.uint8)).resize((px, px), Image.NEAREST)


def _font(size=14):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "C:/Windows/Fonts/msjh.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _montage(tiles, captions, cols=5, px=120, path=None, title=None):
    rows = (len(tiles) + cols - 1) // cols
    top = 30 if title else 0
    W, H = cols * (px + 8) + 8, top + rows * (px + 30) + 8
    im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im); f = _font(13)
    if title:
        d.text((8, 6), title, fill=(20, 20, 20), font=_font(16))
    for i, (t, c) in enumerate(zip(tiles, captions)):
        x, y = 8 + (i % cols) * (px + 8), top + 4 + (i // cols) * (px + 30)
        im.paste(t.resize((px, px), Image.NEAREST), (x, y))
        d.text((x, y + px + 2), c, fill=(30, 30, 30), font=f)
    os.makedirs(OUT, exist_ok=True)
    im.save(path)
    return path


def _rel(p):
    return os.path.relpath(p, HERE).replace("\\", "/")


def _log(tool, args, result):
    os.makedirs(NIGHT, exist_ok=True)
    with open(os.path.join(NIGHT, "tool_log.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "tool": tool, "args": args,
                             "ok": "error" not in result}, ensure_ascii=False) + "\n")


def _history():
    """其他測試 lot 的 CNN 缺陷比例（只用 CNN 判定，不用標籤）。
    注意：WM-811K 有約 38% 的 lot 是整批都判有缺陷，分布兩極，所以原專案「平均＋2σ」的上限會超過 100%、永遠不會觸發。
    這裡改成直接報「中位數」和「歷史上有多少比例的 lot 至少這麼高」。"""
    if "hist" not in _cache:
        h = pd.read_csv(os.path.join(DATA, "history_lots.csv"))
        _cache["hist"] = h.groupby("lot")["pred"].apply(lambda s: (s != NONE).mean()).to_numpy()
    return _cache["hist"]


def _lot_table(lot: str):
    df, maps = _tonight()
    p, _ = _night_preds()
    g = df[df.lot == lot]
    if not len(g):
        raise ValueError(f"今晚沒有這一批：{lot}")
    rows = []
    for _, r in g.iterrows():
        pr = p[r.row]; k = int(pr.argmax()); pred, conf = CLASSES[k], float(pr[k])
        route, why = _route(pred, conf)
        rows.append(dict(wafer_id=r.wafer_id, pred=pred, conf=round(conf, 3), route=route, route_reason=why))
    return g, pd.DataFrame(rows)


def _alerts(t: pd.DataFrame):
    hist = _history()
    rate = float((t.pred != NONE).mean())
    cmp = dict(history_median=round(float(np.median(hist)), 3),
               share_of_history_lots_at_or_above=round(float((hist >= rate - 1e-9).mean()), 3),
               share_of_history_lots_fully_defective=round(float((hist >= 1 - 1e-9).mean()), 3),
               how_to_read="歷史 lot 的缺陷比例分布兩極：一半以上的 lot 很低（中位數就是這裡的 history_median），"
                           "但也有 share_of_history_lots_fully_defective 這麼多的 lot 整批都判有缺陷。"
                           "share_of_history_lots_at_or_above 是「歷史上有多少比例的 lot 缺陷比例至少和這批一樣高」。")
    out = []
    if len(t) >= 5 and rate >= 0.5:
        out.append(f"CNN 判有缺陷的片數過半（{rate:.0%}，歷史 lot 中位數 {cmp['history_median']:.0%}）")
    vc = t.pred[t.pred != NONE].value_counts()
    for cls, c in vc.items():
        if cls == "Near-full":
            out.append(f"有 {c} 片判為 Near-full（依規則一律交給人）")
        elif c >= 3 and c / len(t) >= 0.2:
            out.append(f"{cls} 集中：{c}/{len(t)} 片")
    return out, rate, cmp


# ---------- 工具 ----------
def list_lots() -> dict:
    """列出今晚的批次和異常摘要（都是 CNN 現場判定，不是正確答案）。"""
    df, _ = _tonight()
    lots = []
    for lot in df.lot.drop_duplicates():
        _, t = _lot_table(lot)
        alerts, rate, cmp = _alerts(t)
        vc = t.pred.value_counts().to_dict()
        lots.append(dict(lot=lot, n_wafers=len(t), cnn_pred_counts=vc,
                         cnn_defect_rate=round(rate, 3), history_compare=cmp,
                         n_to_human=int((t.route == "交給人").sum()),
                         n_low_conf=int((t.conf < TAU).sum()),
                         lowest_conf=float(t.conf.min()),
                         alerts=alerts))
    return dict(tonight=lots, n_lots=len(lots), n_wafers=int(len(df)), threshold=TAU, force_review=list(FORCE_REVIEW),
                history_lots=int(len(_history())),
                note="cnn_* 欄位都是 CNN 判定，可能有錯；今晚沒有正確標籤可查。")


def inspect_wafer(wafer: str) -> dict:
    """用 CNN 判一片：類別、校正後信心、前三可能、分流結果、晶圓圖與熱力圖。"""
    df, maps = _tonight()
    i = _row(wafer)
    p, f = _night_preds()
    pr = p[i]; order = np.argsort(-pr)
    k = int(order[0]); pred, conf = CLASSES[k], float(pr[k])
    route, why = _route(pred, conf)
    m = maps[i]
    os.makedirs(OUT, exist_ok=True)
    wp = os.path.join(OUT, f"{wafer}_map.png"); _wafer_img(m).save(wp)
    cp = os.path.join(OUT, f"{wafer}_heat.png"); _cam_img(m, _cam(f[i], k)).save(cp)
    return dict(wafer_id=wafer, lot=str(df.lot[i]), cnn_pred=pred, calibrated_conf=round(conf, 4),
                top3=[dict(cls=CLASSES[j], prob=round(float(pr[j]), 4)) for j in order[:3]],
                margin_top1_top2=round(float(pr[order[0]] - pr[order[1]]), 4),
                route=route, route_reason=why,
                defect_die_ratio=round(float((m == 2).sum() / max((m >= 1).sum(), 1)), 4),
                possible_cause_direction=POSSIBLE_CAUSE.get(pred, "無（判為無缺陷）"),
                wafer_map_png=_rel(wp), heatmap_png=_rel(cp),
                note="熱力圖是模型判斷時注意的位置（越紅越重要），不是缺陷位置的保證。possible_cause_direction 只是常見方向，WM-811K 沒有機台資料。")


def inspect_lot(lot: str) -> dict:
    """看同批晶圓的 CNN 判定分布、哪些片要交給人，並產生整批的晶圓圖拼圖。"""
    g, t = _lot_table(lot)
    _, maps = _tonight()
    alerts, rate, cmp = _alerts(t)
    tiles = [_wafer_img(maps[r], 120) for r in g.row]
    caps = [f"W{int(w):02d} {pd_} {c:.2f}" for w, pd_, c in zip(g.wafer_index, t.pred, t.conf)]
    mp = _montage(tiles, caps, path=os.path.join(OUT, f"{lot}_lot.png"), title=f"{lot}：CNN 判定與信心")
    return dict(lot=lot, n_wafers=len(t), cnn_pred_counts=t.pred.value_counts().to_dict(),
                cnn_defect_rate=round(rate, 3), history_compare=cmp, alerts=alerts,
                wafers=t.to_dict("records"), lot_montage_png=_rel(mp))


def _ref_bank():
    if "ref" not in _cache:
        path = os.path.join(DATA, "ref_bank.npz")
        if not os.path.exists(path):
            return None
        z = np.load(path)
        emb_path = os.path.join(DATA, "ref_emb.npy")
        if os.path.exists(emb_path):
            emb = np.load(emb_path)
        else:
            _, f = _run_cnn(z["maps"]); emb = f.mean((2, 3)); np.save(emb_path, emb)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        _cache["ref"] = (z["maps"], z["labels"], z["wafer_id"], emb)
    return _cache["ref"]


def find_similar(wafer: str, k: int = 5) -> dict:
    """從訓練集案例庫找特徵最像的 k 片（用 CNN 的中間特徵算餘弦相似度），附上它們的正確標籤。"""
    ref = _ref_bank()
    if ref is None:
        return dict(error="相似案例庫（data/ref_bank.npz）還沒建立，現在查不到相似案例。")
    rmaps, rlab, rid, remb = ref
    i = _row(wafer)
    _, f = _night_preds(); _, maps = _tonight()
    q = f[i].mean((1, 2)); q = q / (np.linalg.norm(q) + 1e-9)
    sim = remb @ q; top = np.argsort(-sim)[:k]
    tiles = [_wafer_img(maps[i], 120)] + [_wafer_img(rmaps[j], 120) for j in top]
    caps = ["今晚這片"] + [f"{rlab[j]} {sim[j]:.2f}" for j in top]
    mp = _montage(tiles, caps, cols=k + 1, path=os.path.join(OUT, f"{wafer}_similar.png"), title=f"{wafer} 與訓練集最像的 {k} 片")
    votes = pd.Series([str(rlab[j]) for j in top]).value_counts().to_dict()
    return dict(wafer_id=wafer, similar=[dict(ref_wafer=str(rid[j]), label=str(rlab[j]), similarity=round(float(sim[j]), 3)) for j in top],
                label_votes=votes, bank_size=int(len(rlab)), similar_montage_png=_rel(mp),
                note="案例庫是訓練集每類各抽約 200 片，標籤是訓練集的正確標籤；相似度是 CNN 特徵的餘弦相似度。")


def record_decision(target: str, decision: str, reason: str, by: str, quote: str) -> dict:
    """記錄主管的決定。只能在主管明確說出決定後呼叫，quote 放主管原話。"""
    if decision not in DECISIONS:
        return dict(error=f"decision 只能是 {DECISIONS}")
    if not quote.strip() or not by.strip():
        return dict(error="沒有主管的原話（quote）或姓名（by），不能記錄。agent 不能自己做決定。")
    df, _ = _tonight()
    level = "lot" if target in set(df.lot) else "wafer" if target in set(df.wafer_id) else None
    if level is None:
        return dict(error=f"今晚沒有 {target}")
    rec = dict(time=dt.datetime.now().isoformat(timespec="seconds"), target=target, level=level,
               decision=decision, reason=reason, by=by, quote=quote)
    with open(os.path.join(NIGHT, "decisions.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dict(recorded=rec)


def _decisions():
    p = os.path.join(NIGHT, "decisions.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_handover(notes: str = "") -> dict:
    """依決定紀錄寫交班報告（night/handover.md）。沒有決定的批次標示「未決定、未放行」。"""
    summary = list_lots()
    decs = _decisions()
    last = {}
    for d in decs:
        last[d["target"]] = d
    lines = [f"# 夜班交班報告", "", f"- 產生時間：{dt.datetime.now():%Y-%m-%d %H:%M}",
             f"- 今晚：{summary['n_lots']} 批、{summary['n_wafers']} 片；門檻 {TAU:.2f}，Near-full 一律交給人", "",
             "## 各批狀態", "", "| 批號 | 片數 | CNN 判有缺陷 | 交給人 | 異常提示 | 主管決定 |", "|---|---|---|---|---|---|"]
    undecided = []
    df, _ = _tonight()
    for L in summary["tonight"]:
        d = last.get(L["lot"])
        wafers = df.wafer_id[df.lot == L["lot"]].tolist()
        wdec = {w: last[w] for w in wafers if w in last}      # 逐片的決定會蓋過整批的決定
        if wdec:
            groups = {}
            for w in wafers:
                k = wdec[w]["decision"] if w in wdec else (d["decision"] if d else "未決定")
                groups.setdefault(k, []).append(w.split("-")[-1])
            dec = "；".join(f"{k} {len(v)} 片" + (f"（{'、'.join(v)}）" if len(v) <= 5 else "") for k, v in groups.items())
            by = (d or next(iter(wdec.values())))["by"]
            dec += f"（{by}）"
            if "未決定" in groups:
                undecided.append(f"{L['lot']} 的 {'、'.join(groups['未決定'])}")
        elif d:
            dec = f"{d['decision']}（{d['by']}）"
        else:
            dec = "未決定，未放行"
            undecided.append(L["lot"])
        lines.append(f"| {L['lot']} | {L['n_wafers']} | {L['cnn_defect_rate']:.0%} | {L['n_to_human']} | {'；'.join(L['alerts']) or '無'} | {dec} |")
    lines += ["", "## 決定紀錄", ""]
    if decs:
        for d in decs:
            lines.append(f"- {d['time']}　{d['target']}　**{d['decision']}**　決定者：{d['by']}　理由：{d['reason']}　原話：「{d['quote']}」")
    else:
        lines.append("- 今晚沒有任何主管決定。")
    if undecided:
        lines += ["", "## 尚待處理", "", f"- 以下批次沒有主管決定，維持原狀、未放行：{'、'.join(undecided)}"]
    if notes.strip():
        lines += ["", "## 夜班 agent 備註", "", notes.strip()]
    text = "\n".join(lines) + "\n"
    path = os.path.join(NIGHT, "handover.md")
    open(path, "w", encoding="utf-8").write(text)
    return dict(handover_md=_rel(path), n_decisions=len(decs), undecided=undecided, content=text)


TOOLS = dict(list_lots=list_lots, inspect_wafer=inspect_wafer, inspect_lot=inspect_lot, find_similar=find_similar,
             record_decision=record_decision, write_handover=write_handover)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tool", choices=list(TOOLS))
    ap.add_argument("--wafer"); ap.add_argument("--lot"); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--target"); ap.add_argument("--decision"); ap.add_argument("--reason", default="")
    ap.add_argument("--by", default=""); ap.add_argument("--quote", default=""); ap.add_argument("--notes", default="")
    a = ap.parse_args(argv)
    kw = {"list_lots": {}, "inspect_wafer": dict(wafer=a.wafer), "inspect_lot": dict(lot=a.lot),
          "find_similar": dict(wafer=a.wafer, k=a.k), "write_handover": dict(notes=a.notes),
          "record_decision": dict(target=a.target, decision=a.decision, reason=a.reason, by=a.by, quote=a.quote)}[a.tool]
    try:
        res = TOOLS[a.tool](**kw)
    except Exception as e:  # 工具錯誤也用 JSON 回報，不要讓 agent 猜
        res = dict(error=f"{type(e).__name__}: {e}")
    _log(a.tool, kw, res)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
