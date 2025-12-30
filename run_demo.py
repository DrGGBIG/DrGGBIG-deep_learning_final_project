import torch
import os
import json
import re
from transformers import T5Tokenizer, T5ForConditionalGeneration
from colorama import Fore, Style, init

init(autoreset=True)

# 設定模型與資料路徑
STAGE1_PATH = "./tome_stage1_model"
STAGE2_PATH = "./tome_stage2_model"
DATA_PATH = "law_data.json"
DEVICE = "cpu"

print(f"{Fore.CYAN}正在初始化系統...{Style.RESET_ALL}")

# 載入條文資料
try:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"找不到 {DATA_PATH}，無法顯示條文。")
    
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        law_db = json.load(f)
    
    id_to_content = {item['id']: item['content'] for item in law_db}
    print(f"{Fore.GREEN} 法律資料載入完成 (共 {len(id_to_content)} 條){Style.RESET_ALL}")

except Exception as e:
    print(f"{Fore.RED}資料載入失敗: {e}{Style.RESET_ALL}")
    exit()

# 載入模型
try:
    if not os.path.exists(STAGE1_PATH) or not os.path.exists(STAGE2_PATH):
        raise FileNotFoundError("找不到模型資料夾")

    tokenizer1 = T5Tokenizer.from_pretrained(STAGE1_PATH)
    model1 = T5ForConditionalGeneration.from_pretrained(STAGE1_PATH).to(DEVICE)
    model1.eval()

    tokenizer2 = T5Tokenizer.from_pretrained(STAGE2_PATH)
    model2 = T5ForConditionalGeneration.from_pretrained(STAGE2_PATH).to(DEVICE)
    model2.eval()
    
    print(f"{Fore.GREEN}模型載入完成！準備就緒。{Style.RESET_ALL}")

except Exception as e:
    print(f"{Fore.RED}模型載入失敗: {e}{Style.RESET_ALL}")
    exit()

# 輸入驗證機制
def validate_input(query):
    # 移除前後空白
    clean_q = query.strip()
    
    if not clean_q:
        return False, None # 空字串直接忽略

    # 規則一：檢查非法字元
    if re.search(r'[^\u4e00-\u9fff，、？]', clean_q):          # 允許範圍：繁體中文 (\u4e00-\u9fff) 以及 全形標點 (，、？)
        return False, "問題不合語法，請重新輸入"

    # 規則二：檢查完整性
    if len(clean_q) <= 4:                                     # 四個字之內 (<= 4) 判定為非完整句子
        return False, "這看起來不像法律問題，請重新輸入"

    return True, ""

# 導航與修正
def heuristic_correction(user_query, passage, predicted_id):
    clean_passage = passage.replace(" ", "").replace(".", "").replace("、", "")
    clean_query = user_query.replace(" ", "")

    # 強制導航
    if "分別財產" in clean_query:
        return "民法第1044條"
    if "債" in clean_query and ("還" in clean_query or "清" in clean_query):
        return "民法第1023條"

    if any(k in clean_passage for k in ["合意性交", "重婚", "不堪同居", "意圖殺害", "不治之惡疾", "重大不治之精神病", "生死不明", "故意犯罪"]):
        return "民法第1052條"
    if "最佳利益" in clean_passage or "審酌一切情狀" in clean_passage:
        return "民法第1055-1條"
    if "未成年子女" in clean_passage and "權利義務" in clean_passage:
        return "民法第1055條"
    if "剩餘財產" in clean_passage or "平均分配" in clean_passage:
        return "民法第1030-1條"
    if "受有損害者" in clean_passage or "賠償" in clean_passage or "慰金" in clean_passage:
        return "民法第1056條"
        
    return predicted_id

def get_tome_prediction(query):
    # Stage 1: 生成
    input_ids = tokenizer1(query, return_tensors="pt").input_ids.to(DEVICE)
    outputs1 = model1.generate(
        input_ids, 
        max_length=384, 
        num_beams=2, 
        early_stopping=True,
        repetition_penalty=1.5 
    )
    generated_passage = tokenizer1.decode(outputs1[0], skip_special_tokens=True)
    
    # Stage 2: 預測 ID
    input_ids_2 = tokenizer2(generated_passage, return_tensors="pt").input_ids.to(DEVICE)
    outputs2 = model2.generate(input_ids_2, max_length=50, num_beams=2)
    generated_id = tokenizer2.decode(outputs2[0], skip_special_tokens=True)

    # 最終修正
    final_id = heuristic_correction(query, generated_passage, generated_id)

    # 抓取內容
    final_content = id_to_content.get(final_id, generated_passage)

    return final_content, final_id

# 主程式 
if __name__ == "__main__":
    print("\n" + "="*60)
    print(f"{Fore.YELLOW}法律問答小程式 (TOME Architecture Demo){Style.RESET_ALL}")
    print("資料範圍：民法夫妻財產制 & 離婚")
    print("輸入 'exit' 或 'quit' 離開程式")
    print("="*60 + "\n")

    while True:
        user_query = input(f"{Fore.BLUE}請輸入你的法律問題:(問句請只包含繁體中文與全形，、？) {Style.RESET_ALL}")
        
        if user_query.lower() in ["exit", "quit"]:
            break
        
        # 驗證輸入
        is_valid, error_msg = validate_input(user_query)
        if not is_valid:
            # 為了避免跟上一行的 input 黏在一起，多印一個換行
            if error_msg: 
                print(f"{Fore.RED} {error_msg}{Style.RESET_ALL}\n")
            continue

        print("\n檢索中...\n")
        
        try:
            content, law_id = get_tome_prediction(user_query)

            # 顯示結果
            print("-" * 30)
            print(f"{Fore.MAGENTA}【TOME Stage 1 檢索結果 (相關法條內容)】:{Style.RESET_ALL}")
            print(f"> {content}")
            print("-" * 30)
            print(f"{Fore.GREEN}【TOME Stage 2 最終預測 (法條編號)】:{Style.RESET_ALL}")
            print(f"> {law_id}")
            print("-" * 30)
            print("\n")
            
        except Exception as e:
            print(f"發生錯誤: {e}")