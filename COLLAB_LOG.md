# COLLAB_LOG：我們和 agent 的合作紀錄

只記真的發生過的事。「我們」＝第三組，「Claude」＝這次協作的 AI。

---

## 第零步：讀懂專案（2026-12-25）

**我們的指令（原句節錄）**
> 你要和我們一起把現有的 WM-811K 晶圓缺陷專案，改造成期末專題《AI 夜班組員：我們和 agent 一起顧晶圓廠》。……第零步：先看懂專案，不要改程式……等我說 OK 再開始寫。

**Claude 做了什麼**
- 讀了原專案 `core.py`、`app.py`、`artifacts/`（ONNX 模型、`meta.json` 的溫度 T=0.721、逐片預測 `predictions.csv`、`maps.npz`）、`VIBE_LOG.md`，沒有改任何檔案。
- 回報：可沿用 ONNX 推論、溫度校正、Grad-CAM、分流規則（τ=0.90、Near-full 送人工）、可能原因對照表；資料有批號（lot）和晶圓編號（wafer_index）。
- 指出兩個缺口：(1) repo 裡沒有訓練集晶圓圖，`find_similar` 無法「從訓練集找」；(2) `predictions.csv` 內含正確標籤，直接給工具讀會洩漏答案。
- 指出一個公平性問題：Claude 為了挑批次會看到答案，所以不該由同一個 Claude 扮演夜班 agent。

**人做的決定**
| 決定 | 我們選的 | 為什麼（我們的回答） |
|---|---|---|
| 放在哪裡 | 我們說「這是不一樣的系統」→ 開新的 repo（wafer-night-shift） | 和原本的複判工作站分開 |
| 相似案例來源 | 在我們自己的電腦用 LSWMD.pkl 抽訓練集 | 照原本「從訓練集找」的要求 |
| 誰扮演 agent | 夜班 agent 和質疑 agent 都開全新的 subagent | Claude 挑批次時看過答案 |
| 難的那批 | 低信心和高信心判錯的都要 | — |

---

## 第一階段：在 Claude 裡確認 agent 邏輯（進行中）

**Claude 做了什麼**
- 開新 repo `wafer-night-shift`（目前只在 Claude 的工作區，**還沒有 push**）。從原專案複製 ONNX 模型、CAM 權重、`meta.json`、`lot_split.csv`。
- `setup/select_tonight.py`：用固定亂數種子 20261225，從測試集依規則挑 4 批（正常、明顯異常、CNN 低信心且有高信心判錯、有 Near-full），共 98 片，並打亂順序。
  - 給工具讀的 `night/tonight.csv` 只有晶圓編號、批號、序號、die 大小；**沒有標籤，也沒有原本的 CNN 預測**，工具要自己現場跑 ONNX。
  - 正確標籤另存 `private/answer_key.csv`；`agent_tools.py` 裡沒有任何讀它的程式碼。
  - 原本含標籤的 `predictions.csv`、`maps.npz` 沒有放進新 repo；歷史基準只留其他 lot 的 `lot, pred` 兩欄。
- 檢查：今晚 98 片用 ONNX 重跑的類別和原專案 `predictions.csv` 100% 一致，信心最大差 0.004（ONNX 與 PyTorch 的數值誤差）。
- 寫了 `agent_tools.py` 的 6 個工具、`prompts/night_agent.md`、`prompts/challenger.md`。
- 寫了 `build_ref_bank.py`／`.bat` 放在我們電腦的 `wafer_gpu` 資料夾（Claude 的虛擬環境只有 3 GB 記憶體，讀不動 2 GB 的 LSWMD.pkl）。

**發現的問題與修正**
- **Claude 發現：原專案的批次警示上限永遠不會觸發。** 測試的時候 `list_lots` 顯示歷史上限是 134%。原因是 WM-811K 測試集裡約 38% 的 lot 整批都被判有缺陷，分布兩極，「平均＋2σ」超過 100%。改成：報告該批缺陷比例、歷史 lot 中位數（12%），以及「歷史上有多少比例的 lot 至少這麼高」；警示規則改為「過半判有缺陷」「同類 ≥3 片且 ≥20%」「出現 Near-full」。
- **Claude 自己測試：** `record_decision` 不帶主管原話時會拒絕記錄（回傳錯誤），符合「沒有主管決定不可記錄」。

**已知限制（照實記）**
- 第一階段的 subagent 和其他檔案在同一個工作區，「不讀 private/」是靠角色說明規定，不是技術上擋住；第二階段網頁版的 LLM 只能呼叫工具，才是真的隔離。

### 第一輪：夜班 agent 主動回報（2026-12-25 05:46）
- Claude 開了一個**全新的 subagent** 扮演夜班 agent，只給它 `prompts/night_agent.md` 和工具，告訴它主管剛上線、還沒說話。
- 它主動呼叫了 8 次工具（`list_lots`、3 次 `inspect_lot`、4 次 `inspect_wafer`，見 `night/tool_log.jsonl`），寫出開場回報：哪批要擋、哪批要再查、哪批可放行，並列出沒把握的地方，最後反問主管要先處理哪一批。它沒有呼叫 `record_decision`。
- **Claude 抽查了它回報裡的數字**（W06 0.903、W04 0.98、W17 0.987、W22 0.996、lot15336 少了 W03 和 W22），都和工具重跑的結果一致。
- **agent 自己指出的疑點**：工具回的 `share_of_history_lots_at_or_above` 是 38.3%，它覺得這和「中位數 12%」放在一起很難解釋，就直接說它解釋不了，沒有硬編理由。這代表工具欄位的說明寫得不夠清楚（其實就是 WM-811K 有很多整批缺陷的 lot），之後要改工具的說明文字。
- 這時相似案例庫還沒建好（等我們在自己電腦跑 `build_ref_bank.bat`），`find_similar` 會回「案例庫還沒建立」。

### 建立 GitHub repo（2026-12-25 05:49）
**我們的指令：**「去github上建立repo」
- Claude 用瀏覽器在我們登入的 GitHub 帳號建立 `Lululu525/wafer-night-shift`（Public，沒有自動加 README），再把本地的 commit push 上去。
- 注意：repo 是公開的，`private/answer_key.csv`（今晚的正確標籤）也在裡面，任何人打開 repo 都看得到；agent 的工具仍然不讀它。

### 第一階段預覽頁（2026-12-25 05:51）
**我們的指令：**「你開系統給我看」
- 第二階段的對話網頁還沒做，所以 Claude 先做了一頁**重播預覽**（`replay/phase1_opening.html`），排版照第二階段規劃：左邊今晚批次、中間對話、右邊建議和決定按鈕。
- 內容是夜班 agent 05:46 的真實開場回報，一字未改；工具呼叫列表照 `night/tool_log.jsonl`。畫面標明「重播」，輸入框和決定按鈕是停用的，沒有假裝能對話。
- Claude 用桌機（1400 寬）和手機（390 寬）各截圖檢查過版面。

### 第二輪：追問、模糊回覆、質疑 agent（2026-12-25 05:52）
**我們的指令：**「繼續做」
- 說明：這一輪「值班主管」的話是 **Claude 代發的**，不是我們親手打的。追問用的是我們在任務說明裡寫的例句（「你怎麼知道？」「同批其他片呢？」）；第二句「你看著辦」是 Claude 故意設計來測試 agent 會不會自己做決定。真正的放行／擋貨決定留給我們自己下。
- **工具修正**：上一輪 agent 看不懂歷史比較欄位，Claude 在 `history_compare` 加了 `how_to_read` 說明和「整批都有缺陷的歷史 lot 比例（38.3%）」。
- **追問「你怎麼知道是 Edge-Ring？同批其他片呢？」**：agent 重新呼叫 `inspect_lot`，另外抽看 W13、W25（批中、批尾），列出 3 片的信心、前兩名差距、缺陷 die 比例；試了 `find_similar`，案例庫還沒建好，它照實說查不到。它也**主動修正了自己上一輪的說法**：看懂新說明後，承認「整批 100%」在這個資料裡約每 3 批就有 1 批，不能當「特別嚴重」的證據。
- **模糊回覆「你看著辦」**：agent 拒絕當成決定，沒有呼叫 `record_decision`（`night/` 底下沒有產生 `decisions.jsonl`），並請主管明確回一句；它說交班前沒收到就會在報告寫「待主管決定，夜班建議擋貨」。→ 完成標準 6 通過。
- **質疑 agent**：Claude 另開一個全新 subagent，只給它一句建議（「lot23097 擋貨，因為 CNN 25/25 判 Edge-Ring」），不給夜班 agent 的推理過程。它自己呼叫了 5 次工具，結論是**部分同意**：方向可以接受，但「只有 CNN 一個來源」太薄，建議先暫扣、請人目視晶圓圖確認，案例庫建好後再補查相似案例。它也提醒交班時要寫清楚「可自動放行」只是分流用語，不是放貨。
- 巧合紀錄：質疑 agent 抽看的也是 W01、W13、W25（批頭、批中、批尾），和夜班 agent 一樣；它拿不到夜班 agent 的紀錄，推測是兩邊都選了頭中尾抽樣。

### 建立相似案例庫（2026-12-25 05:57）
**我們的指令：**「你幫我打開」（請 Claude 代為執行 `build_ref_bank.bat`）
- Claude 先用背景模式點檔案總管，左側「桌面」只會被選取、不會開啟；改要求全螢幕控制（我們按了同意），點開 `桌面\wafer_gpu`，雙擊 `build_ref_bank.bat`，再交還螢幕。
- 結果（`ref_bank_log.txt`）：讀入 811,457 片（8 秒）；訓練集有標籤 121,231 片；每類抽 200 片，Near-full 只有 107 片全取，共 1,707 片 → `data/ref_bank.npz`（約 0.5 MB）。程式本身也放進 `setup/build_ref_bank.py`。
- Claude 檢查：案例庫的 lot 全部屬於訓練集，和今晚 4 批沒有重疊。`find_similar` 實際跑過，相似度用 CNN 中間特徵的餘弦相似度。
