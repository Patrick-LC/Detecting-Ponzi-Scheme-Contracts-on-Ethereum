# 以太坊龐氏合約偵測｜畢業研究

這份研究探討能否從以太坊交易紀錄擷取特徵，區分不同交易行為。實驗比較決策樹、隨機森林、XGBoost 與神經網路的分類結果。

[主要模型比較程式](etherscan/final.py) · [CNN 實驗](etherscan/cnn_model.py) · [參數實驗](etherscan/test/) · [既有圖表](etherscan/final/)

## 從交易紀錄建立特徵

[主要程式選取 45 個欄位](etherscan/final.py#L20-L31)，將每筆樣本整理為數值向量。下列是其中幾種訊號。

| 特徵群組 | 例子 | 研究問題 |
| --- | --- | --- |
| 交易頻率與時間 | 收付款間隔、首末筆交易的時間跨度 | 活動集中在短時間內，還是持續發生？ |
| 往來地址 | 不同收款與付款地址數 | 資金流向集中或分散？ |
| 金額分布 | 最小、最大、平均與累計收付款 | 少數大額交易是否主導總量？ |
| 合約與代幣互動 | 建立合約數、ERC-20 交易次數 | 不同行為特徵能否補充單純的金額資訊？ |

## 實驗設計

[傳統模型](etherscan/final.py#L45-L79) 包括隨機森林、XGBoost，以及採用 Gini 和 Entropy 的兩個決策樹版本。[全連接神經網路](etherscan/final.py#L80-L113) 使用兩層隱藏層、Dropout 與提前停止。各模型輸出準確率、精確率、召回率及 F1 分數，便於比較誤判和漏判的取捨。

## 如何解讀資料與結果

- 主要程式以 `FLAG` 作為分類標籤。儲存庫沒有附上完整的訓練 CSV、標籤定義或可核對的地址清單。仍需確認正例是否專指龐氏合約，才能解釋特定類別的辨識率。
- 舊版實驗先對完整資料補值與標準化，之後再切分訓練與測試集。神經網路也沿用測試集做提前停止。這兩個選擇會影響獨立評估，故此處不以舊分數宣稱泛化效果。
- 若要重新評估，應先切分訓練、驗證與保留測試集，只以訓練集估計補值與標準化參數。用驗證集選模與提前停止，最後才對保留測試集評分。

## 閱讀與檢查

保留原始研究程式。訓練需自行提供符合欄位定義的資料、調整讀取位置，並準備 NumPy、pandas、scikit-learn、XGBoost 及 Keras 執行環境。以下指令只用 Python 標準函式庫檢查欄位清單，不會載入模型或開始訓練。

```bash
python3 - <<'PY'
import ast
from pathlib import Path

tree = ast.parse(Path("etherscan/final.py").read_text(encoding="utf-8"))
columns = next(ast.literal_eval(node.value) for node in ast.walk(tree)
               if isinstance(node, ast.Assign)
               and getattr(node.targets[0], "id", None) == "selected_features")
assert len(columns) == len(set(columns)) == 45 and "FLAG" not in columns
print("45 unique input features")
PY
```
