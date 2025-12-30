import re
import json
import os

input_filename = "raw_law.txt"
output_filename = "law_data.json"

def parse_law_text(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到 {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    data = []
    current_article = None
    current_content = []

    # Regex 更新：
    # 針對新格式 "..第 1052 條"
    # ^\.\.  -> 開頭必須是兩個點
    # 第      -> 接這一個第
    # (\d+(?:-\d+)?) -> 抓取數字 (包含 1055-1 這種 dash)
    article_pattern = re.compile(r"^\.\.第\s*(\d+(?:-\d+)?)\s*條")

    for line in lines:
        line = line.strip()
        if not line: continue

        # 1. 檢查是否為「條號」 (..第XXX條)
        match = article_pattern.match(line)
        if match:
            # 如果已經有正在處理的條文，先存檔
            if current_article:
                full_content = "".join(current_content)
                # 雙重確認：只有內容不為空，且不是刪除的條文才存
                if full_content and "（刪除）" not in full_content:
                    data.append({
                        "id": f"民法第{current_article}條",
                        "content": full_content
                    })
            
            # 開始新的一條
            current_article = match.group(1)
            current_content = []
            continue

        # 2. 檢查是否為「內容」 (...內容)
        if line.startswith("..."):
            # 去掉開頭的三個點，只保留文字
            clean_text = line[3:] 
            if current_article:
                current_content.append(clean_text)
            continue

        # 3. 其他狀況 (如 ".第一款", "第四節")
        # 這些是結構標題，既不是條號也不是內容，直接忽略不處理
        pass

    # 迴圈結束後，存入最後一筆
    if current_article:
        full_content = "".join(current_content)
        if full_content and "（刪除）" not in full_content:
            data.append({
                "id": f"民法第{current_article}條",
                "content": full_content
            })

    return data

# 執行轉換
try:
    dataset = parse_law_text(input_filename)
    
    # 寫入 JSON
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
        
    print(f"✅ 成功轉換 {len(dataset)} 條法律")
    print(f"📂 已儲存為 {output_filename}")
    
    if len(dataset) > 0:
        print(f"👀 範例資料 (第一筆): {dataset[0]}")
    else:
        print("⚠️ 警告：沒有抓到任何資料，請檢查 raw_law.txt 格式是否正確 (需包含 ..第XXX條)")

except Exception as e:
    print(f"❌ 發生錯誤: {e}")