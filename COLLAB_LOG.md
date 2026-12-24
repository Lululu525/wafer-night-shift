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
