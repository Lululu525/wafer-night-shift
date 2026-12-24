"""產生 web/tools_data.json（所有工具結果＋圖，base64 內嵌）與 web/answers.json。"""
import base64, json, os, shutil, sys
import pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import agent_tools as A
df, _ = A._tonight(); imgs = {}
def keep(p):
    k = "img/" + os.path.basename(p); imgs[k] = "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode(); return k
data = {"list_lots": A.list_lots(), "lots": {}, "wafers": {}, "similar": {}}
for lot in df.lot.drop_duplicates():
    r = A.inspect_lot(lot); r["lot_montage_png"] = keep(r["lot_montage_png"]); data["lots"][lot] = r
for w in df.wafer_id:
    r = A.inspect_wafer(w); r["wafer_map_png"] = keep(r["wafer_map_png"]); r["heatmap_png"] = keep(r["heatmap_png"]); data["wafers"][w] = r
    s = A.find_similar(w, 5); s["similar_montage_png"] = keep(s["similar_montage_png"]); data["similar"][w] = s
data["rules"] = {"threshold": A.TAU, "force_review": list(A.FORCE_REVIEW), "possible_cause": A.POSSIBLE_CAUSE}
data["images"] = imgs
json.dump(data, open("web/tools_data.json", "w"), ensure_ascii=False)
k = pd.read_csv("private/answer_key.csv")
json.dump({r.wafer_id: r.label for r in k.itertuples()}, open("web/answers.json", "w"), ensure_ascii=False)
print("ok", len(data["wafers"]), "wafers")
