"""結束後揭曉：讀 private/answer_key.csv，比對 CNN、夜班 agent 的建議、主管的決定。
用法：python setup/reveal.py            → 印出結果並寫 night/reveal.md

判對錯的方式（每片晶圓）：
- 正確標籤是有缺陷（不是 none）：擋貨＝對、放行＝錯（漏放）、再查＝保留（交給人再看，不算對也不算錯）
- 正確標籤是 none：放行＝對、擋貨＝錯（誤擋）、再查＝保留
- agent 沒有明確建議、說「請主管決定」的片記為「未建議」，不算對錯
夜班 agent 的建議寫在 AGENT_ADVICE（來自 night/tool_log 之外的對話紀錄，見 COLLAB_LOG），主管的決定讀 night/decisions.jsonl。
"""
import json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import agent_tools as A  # noqa: E402

# 夜班 agent 在開場回報（2026-12-25 05:47）給的建議，原文見 replay/phase1_opening.html
AGENT_ADVICE = {
    "lot23097": "擋貨",
    "lot15336": "再查",
    "lot47499": {"W10": "擋貨", "W11": "再查", "W12": "再查", "W20": "再查", "W25": "再查",
                 "W17": "未建議", "W22": "未建議",  # agent 原話：「這兩片過了門檻，但 CNN 判它們有缺陷，要不要放行請主管決定」
                 "*": "放行"},
    "lot45197": "放行",
}


def advice_for(wafer_id, lot):
    a = AGENT_ADVICE[lot]
    if isinstance(a, str):
        return a
    return a.get(wafer_id.split("-")[-1], a["*"])


def judge(decision, label):
    if decision == "未建議":
        return "未建議"
    if decision == "再查":
        return "保留"
    bad = label != "none"
    if decision == "擋貨":
        return "對" if bad else "錯（誤擋）"
    return "錯（漏放）" if bad else "對"


key = pd.read_csv(os.path.join(HERE, "private", "answer_key.csv"))
df, _ = A._tonight()
p, _ = A._night_preds()
df["cnn"] = [A.CLASSES[i] for i in p.argmax(1)]
df = df.merge(key[["wafer_id", "label", "kind"]], on="wafer_id")
last, first = {}, {}
for d in A._decisions():
    last[d["target"]] = d["decision"]
    first.setdefault(d["target"], d["decision"])
df["human"] = [last.get(w, last.get(l, "未決定")) for w, l in zip(df.wafer_id, df.lot)]
df["human_first"] = [first.get(w, first.get(l, "未決定")) for w, l in zip(df.wafer_id, df.lot)]
df["agent"] = [advice_for(w, l) for w, l in zip(df.wafer_id, df.lot)]
df["cnn_right"] = df.cnn == df.label
df["human_j"] = [judge(d, l) if d != "未決定" else "未決定" for d, l in zip(df.human, df.label)]
df["agent_j"] = [judge(d, l) for d, l in zip(df.agent, df.label)]
df["human_first_j"] = [judge(d, l) if d != "未決定" else "未決定" for d, l in zip(df.human_first, df.label)]

lines = ["# 揭曉：今晚的正確答案", ""]
lines += ["| 批號 | 這批其實是 | 正確標籤分布 | CNN 類別判對 | 夜班 agent 建議（對／錯／保留） | 主管決定（對／錯／保留） |", "|---|---|---|---|---|---|"]
kind_name = {"normal": "正常批", "anomaly": "明顯異常批", "hard": "CNN 沒把握／判錯的批", "nearfull": "有 Near-full 的批"}


def tally(s):
    t = f"{(s == '對').sum()}／{s.str.startswith('錯').sum()}／{(s == '保留').sum()}"
    return t + (f"（另 {(s == '未建議').sum()} 片交主管、未建議）" if (s == "未建議").any() else "")


for lot, g in df.groupby("lot", sort=False):
    lines.append(f"| {lot} | {kind_name.get(g.kind.iloc[0], g.kind.iloc[0])} | {g.label.value_counts().to_dict()} | {g.cnn_right.sum()}/{len(g)} | {tally(g.agent_j)} | {tally(g.human_j)} |")
lines += ["", f"**合計（{len(df)} 片）**　CNN 類別判對 {df.cnn_right.sum()}／{len(df)}；"
          f"夜班 agent 對／錯／保留 = {tally(df.agent_j)}；主管最後決定 對／錯／保留 = {tally(df.human_j)}；"
          f"主管第一次決定（agent 提醒前）對／錯／保留 = {tally(df.human_first_j)}", ""]
chg = df[df.human_first != df.human]
if len(chg):
    lines += ["## agent 提醒後主管改掉的決定", ""]
    lines += [f"- {r.wafer_id}：{r.human_first}（{r.human_first_j}）→ {r.human}（{r.human_j}），正確標籤 {r.label}" for r in chg.itertuples()]
    lines.append("")
diff = df[df.human != df.agent]
lines += ["## 主管和夜班 agent 意見不同的片", ""]
if len(diff):
    lines += ["| 晶圓 | 正確標籤 | CNN | agent 建議 | 主管決定 |", "|---|---|---|---|---|"]
    lines += [f"| {r.wafer_id} | {r.label} | {r.cnn} | {r.agent}（{r.agent_j}） | {r.human}（{r.human_j}） |" for r in diff.itertuples()]
else:
    lines.append("- 沒有。")
wrong = df[df.human_j.str.startswith("錯") | df.agent_j.str.startswith("錯")]
lines += ["", "## 判錯的片", ""]
lines += [f"- {r.wafer_id}：正確是 {r.label}，CNN 判 {r.cnn}；agent 建議 {r.agent}（{r.agent_j}），主管 {r.human}（{r.human_j}）" for r in wrong.itertuples()] or ["- 沒有。"]
text = "\n".join(lines) + "\n"
open(os.path.join(HERE, "night", "reveal.md"), "w", encoding="utf-8").write(text)
print(text)
