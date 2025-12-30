import json
import os
import torch
import time
import datetime
import re
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration
from torch.optim import AdamW
from tqdm import tqdm
from colorama import Fore, Style, init
import random 
import itertools 

init(autoreset=True)

# 設定參數
MODEL_NAME = "Langboat/mengzi-t5-base"
EPOCHS = 5           
BATCH_SIZE = 4
MAX_LEN = 384
DEVICE = "cpu"

print(f"{Fore.CYAN}正在初始化設定...{Style.RESET_ALL}")
print(f"使用處理器: {Fore.YELLOW}{DEVICE} (本機 CPU 模式){Style.RESET_ALL}")

# 讀取資料
file_path = "law_data.json"
if os.path.exists(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        law_data = json.load(f)
    print(f"成功讀取資料，共 {len(law_data)} 條法律")
else:
    print(f"{Fore.RED}找不到 law_data.json{Style.RESET_ALL}")
    exit()


# 自動語句生成引擎
def generate_qa_data():
    qa_map = {}
    
    # 定義詞彙庫
    subjects = ["老公", "老婆", "配偶", "另一半", "先生", "太太", "丈夫", "妻子"]
    
    # 1052條 (離婚事由)
    adultery_acts = ["外遇", "偷吃", "出軌", "有小三", "有小王", "跟別人上床", "不忠", "搞外遇", "戴綠帽", "跟別人發生性關係"]
    abuse_acts = ["打我", "家暴", "對我動手", "虐待我", "精神虐待", "冷暴力", "辱罵我", "肢體暴力", "不堪同居之虐待"]
    crime_acts = ["坐牢", "被關", "被判刑", "犯罪入獄", "故意犯罪"]
    disease_acts = ["有不治之症", "得了絕症", "有惡疾", "有性病", "有重大不治之精神病", "發瘋了", "精神分裂", "患有重病"]
    desert_acts = ["離家出走", "失蹤", "不回家", "惡意遺棄", "生死不明", "找不到人"]
    
    divorce_qs = ["可以離婚嗎？", "能離婚嗎？", "可以訴請離婚嗎？", "符合離婚條件嗎？", "我想離婚可以嗎？", "法律上能判離嗎？", "這構成離婚理由嗎？"]

    # 1052 組合生成
    qa_1052 = []
    for s in subjects:
        for act in adultery_acts + abuse_acts + crime_acts + disease_acts + desert_acts:
            for q in divorce_qs:
                qa_1052.append(f"{s}{act}{q}")
                qa_1052.append(f"如果{s}{act}{q}") 
    qa_map["民法第1052條"] = qa_1052

    # 1055 & 1055-1 (監護權)
    custody_keywords = ["小孩", "孩子", "兒子", "女兒", "子女", "未成年子女", "寶寶"]
    custody_qs = ["歸誰？", "監護權怎麼判？", "跟誰住？", "判給誰？", "會判給我嗎？", "探視權怎麼算？", "撫養權歸誰？"]
    condition_keywords = ["沒工作", "沒收入", "沒錢", "經濟能力差", "是全職媽媽", "是全職爸爸", "收入比較少"]
    
    qa_1055 = [] 
    for k in custody_keywords:
        for q in custody_qs:
            qa_1055.append(f"離婚後{k}{q}")
            qa_1055.append(f"{k}{q}")
    qa_map["民法第1055條"] = qa_1055

    qa_1055_1 = [] 
    for s in subjects + ["我"]:
        for cond in condition_keywords:
            for k in custody_keywords:
                 qa_1055_1.append(f"{s}{cond}，{k}會判給誰？")
                 qa_1055_1.append(f"{s}{cond}，能爭取{k}嗎？")
    qa_map["民法第1055-1條"] = qa_1055_1

    # 1030-1 (財產分配)
    money_keywords = ["財產", "錢", "房子", "存款", "股票", "資產", "婚後財產", "剩餘財產"]
    distribute_qs = ["怎麼分？", "要分一半嗎？", "是一人一半嗎？", "可以分嗎？", "怎麼算？", "分配請求權是什麼？"]
    
    qa_1030_1 = []
    for k in money_keywords:
        for q in distribute_qs:
            qa_1030_1.append(f"離婚{k}{q}")
            qa_1030_1.append(f"離婚後{k}{q}")
    qa_map["民法第1030-1條"] = qa_1030_1

    # 1056 (損害賠償)
    damage_qs = ["要賠多少？", "可以求償嗎？", "要給精神賠償嗎？", "可以要撫恤金嗎？", "精神撫慰金多少？"]
    qa_1056 = []
    for s in subjects:
        for act in ["外遇", "家暴", "出軌", "有過失"]:
            for q in damage_qs:
                qa_1056.append(f"{s}{act}，{q}")
    qa_map["民法第1056條"] = qa_1056

    # 1023 (債務)
    debt_keywords = ["欠錢", "卡債", "負債", "貸款", "債務", "欠債"]
    debt_qs = ["我要還嗎？", "會影響我嗎？", "是共同承擔嗎？", "要幫忙還嗎？", "離婚後怎麼算？"]
    qa_1023 = []
    for s in subjects:
        for d in debt_keywords:
            for q in debt_qs:
                qa_1023.append(f"{s}{d}，{q}")
                qa_1023.append(f"{s}的{d}，{q}")
    qa_map["民法第1023條"] = qa_1023
    
    # 1044 (分別財產)
    qa_1044 = [
        "分別財產制怎麼分？", "分別財產制離婚還要分錢嗎？", "分別財產制是什麼？",
        "我們約定分別財產制，財產怎麼算？", "採用分別財產制，有剩餘財產分配嗎？"
    ]
    qa_map["民法第1044條"] = qa_1044

    return qa_map

# 產生大量問答資料
custom_qa_map = generate_qa_data()

# 統計生成數量
total_qa_count = sum(len(v) for v in custom_qa_map.values())
print(f"{Fore.GREEN}自動語句生成完畢！共生成 {total_qa_count} 句考古題{Style.RESET_ALL}")

# 資料集類別
class LawDataset(Dataset):
    def __init__(self, data, tokenizer, max_len):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        input_enc = self.tokenizer(
            item['input'], 
            max_length=self.max_len, 
            padding="max_length", 
            truncation=True, 
            return_tensors="pt"
        )
        target_enc = self.tokenizer(
            item['target'], 
            max_length=self.max_len, 
            padding="max_length", 
            truncation=True, 
            return_tensors="pt"
        )
        return {
            "input_ids": input_enc.input_ids.squeeze(),
            "attention_mask": input_enc.attention_mask.squeeze(),
            "labels": target_enc.input_ids.squeeze()
        }

# 準備訓練資料
training_pairs_stage1 = [] 
training_pairs_stage2 = []

print(f"{Fore.YELLOW}正在生成訓練資料...{Style.RESET_ALL}")

# 設定每個法條取170句
TARGET_SAMPLES = 170 

for item in law_data:
    full_text = item['content']
    doc_id = item['id']
    
    # 雜訊清洗
    full_text = re.sub(r'\.([一二三四五六七八九十]+、)', r'\1', full_text)

    # 基礎資料(條文切片)
    base_queries = [
        full_text[:30],
        full_text[-30:],
        doc_id 
    ]
    for q in base_queries:
        training_pairs_stage1.append({"input": q, "target": full_text})
    
    # 考古題(平衡採樣策略)
    if doc_id in custom_qa_map:
        qa_list = custom_qa_map[doc_id]
        
        # 如果資料太少，複製補滿到 TARGET_SAMPLES
        while len(qa_list) < TARGET_SAMPLES:
            qa_list += qa_list 
            
        # 如果資料太多，隨機取 TARGET_SAMPLES
        if len(qa_list) > TARGET_SAMPLES:
            qa_list = random.sample(qa_list, TARGET_SAMPLES)
        else:
            qa_list = qa_list[:TARGET_SAMPLES] 
            
        for q in qa_list:
            training_pairs_stage1.append({"input": q, "target": full_text})

    # Stage 2 抗噪訓練
    stage2_inputs = [
        full_text,
        full_text[:60],
        full_text[:120],
        full_text[20:150] if len(full_text)>150 else full_text
    ]
    
    repeat_times = 5 if doc_id in custom_qa_map else 1
    
    for _ in range(repeat_times):
        for s2_input in stage2_inputs:
            training_pairs_stage2.append({"input": s2_input, "target": doc_id})

# 打亂資料
random.shuffle(training_pairs_stage1)
random.shuffle(training_pairs_stage2)

print(f"Stage 1 訓練樣本數: {len(training_pairs_stage1)}")
print(f"Stage 2 訓練樣本數: {len(training_pairs_stage2)}")

tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)

# 訓練函數
def train_stage(stage_name, train_data, save_path):
    print(f"\n{Fore.GREEN}======== 開始訓練 {stage_name} ========{Style.RESET_ALL}")
    
    # 開始計時
    start_time = time.time()
    
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)
    dataset = LawDataset(train_data, tokenizer, MAX_LEN)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = AdamW(model.parameters(), lr=1e-4)

    model.train()
    
    for epoch in range(EPOCHS):
        total_loss = 0
        loop = tqdm(loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch in loop:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")
        
        # 存檔
        print(f"\n{Fore.CYAN}正在儲存 Epoch {epoch+1} 的模型...{Style.RESET_ALL}")
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        print(f"{Fore.GREEN}Epoch {epoch+1} 已備份成功！{Style.RESET_ALL}")

    # 結束計時
    end_time = time.time()
    elapsed_time = end_time - start_time
    # 格式化為 時:分:秒
    time_str = str(datetime.timedelta(seconds=int(elapsed_time)))
    print(f"\n{Fore.YELLOW} {stage_name} 訓練總耗時: {time_str}{Style.RESET_ALL}")

# 執行主程式
if __name__ == "__main__":
    train_stage("Stage 1 (Passage Gen)", training_pairs_stage1, "tome_stage1_model")
    train_stage("Stage 2 (ID Gen)", training_pairs_stage2, "tome_stage2_model")
    print(f"\n{Fore.GREEN}訓練完成！請執行 run_demo.py{Style.RESET_ALL}")