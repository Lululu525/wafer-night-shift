# AI 夜班組員：我們和 agent 一起顧晶圓廠

值班主管（人）和夜班 agent 一起看今晚進線的晶圓：agent 判片、調查、回報、回答追問；質疑 agent 獨立檢查建議；最後由主管決定放行／擋貨／再查，agent 寫交班報告。

- 模型：沿用 [wafer-review-station](https://github.com/Lululu525/wafer-review-station) 的 CNN（`model/wafer_cnn.onnx`，溫度校正 T=0.721），不重訓。
- `agent_tools.py`：6 個工具，命令列輸出 JSON（第二階段網頁共用）。
- `prompts/`：夜班 agent、質疑 agent 的角色說明。
- `night/`：今晚 4 批 98 片（測試集，沒有標籤）。`private/answer_key.csv` 是正確標籤，工具不讀，結束後才揭曉。
- `setup/select_tonight.py`：挑今晚批次的程式（建置時跑一次）。
- `COLLAB_LOG.md`：我們和 agent 合作的紀錄。

目前進度：第一階段（在 Claude 裡確認 agent 邏輯）。
