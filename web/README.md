# AI 夜班組員：模擬版網頁

用瀏覽器打開 `index.html`（需要用 http 伺服器，例如 `python -m http.server`，直接雙擊檔案會讀不到 JSON）。

- **模擬模式**：夜班 agent、質疑 agent 是**規則式程式**（不是大型語言模型、不需要 API key）。
  每個數字都來自第一階段同一套工具（`agent_tools.py`）事先跑好的結果 `tools_data.json`：今晚 98 片的 CNN 判定、熱力圖、訓練集相似案例。工具結果裡沒有正確標籤。
- **重播模式**：第一階段真實的 Claude subagent 對話紀錄（`replay.json`），畫面標明「重播」。
- `answers.json`：正確標籤，只有按「揭曉」時才讀。
- 重新產生 `tools_data.json`：見 `setup/build_web_data.py`。
