import json
import os
import google.generativeai as genai
import time

# Khởi tạo Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def generate_nli_data_batch(batch_size=50):
    """Sử dụng Gemini để tạo dữ liệu NLI mới (premise, hypothesis, label)"""
    
    prompt = f"""Bạn là chuyên gia tạo dữ liệu Natural Language Inference (NLI) tiếng Việt.

Hãy tạo {batch_size} cặp dữ liệu NLI với các thành phần:
- premise: Câu tiền đề (tình huống, sự thật)
- hypothesis: Câu giả thuyết (phát biểu cần xác minh)
- label: Mối quan hệ logic (contradiction/entailment/neutral)
- note: Giải thích ngắn gọn tại sao có label đó

YÊU CẦU:
1. Premise và hypothesis phải là câu tiếng Việt tự nhiên, đa dạng chủ đề (cuộc sống, công việc, thể thao, giáo dục, v.v.)
2. Label phải chính xác:
   - "contradiction": hypothesis mâu thuẫn với premise
   - "entailment": hypothesis suy ra được từ premise
   - "neutral": không đủ thông tin từ premise
3. Cân bằng số lượng: khoảng {batch_size//3} mẫu mỗi loại label
4. Note giải thích rõ ràng bằng tiếng Việt

Trả lời theo format JSON array với key "data":

{{
  "data": [
    {{
      "premise": "...",
      "hypothesis": "...",
      "label": "contradiction|entailment|neutral",
      "note": "..."
    }},
    ...
  ]
}}

Chỉ trả JSON, không giải thích thêm."""

    try:
        model = genai.GenerativeModel('gemini-2.0-flash')
        response = model.generate_content(prompt)
        
        # Parse JSON response
        response_text = response.text.strip()
        
        # Xử lý nếu response có markdown code block
        if response_text.startswith('```'):
            response_text = response_text.split('```')[1]
            if response_text.startswith('json'):
                response_text = response_text[4:]
            response_text = response_text.strip()
        
        result = json.loads(response_text)
        data_items = result.get('data', [])
        
        # Validate dữ liệu
        valid_items = []
        for item in data_items:
            if all(key in item for key in ['premise', 'hypothesis', 'label', 'note']):
                if item['label'] in ['contradiction', 'entailment', 'neutral']:
                    valid_items.append(item)
        
        print(f"  ✅ Tạo được {len(valid_items)}/{batch_size} items hợp lệ")
        return valid_items
    
    except Exception as e:
        print(f"  ❌ Lỗi khi gọi Gemini API: {e}")
        if 'response' in locals():
            print(f"  Response text: {response.text[:200]}...")
        return []

def generate_nli_dataset(output_file, total_items=1000, batch_size=50):
    """Tạo dataset NLI hoàn chỉnh"""
    
    print(f"🎯 Mục tiêu: Tạo {total_items} mẫu dữ liệu NLI")
    print(f"📦 Batch size: {batch_size} items/request")
    print(f"🔢 Số batch cần: {(total_items + batch_size - 1) // batch_size}\n")
    
    all_data = []
    generated_count = 0
    batch_num = 1
    
    # Đọc file hiện tại nếu có (để tiếp tục)
    if os.path.exists(output_file):
        print(f"📂 File đã tồn tại, đang đọc dữ liệu cũ...")
        with open(output_file, 'r', encoding='utf-8') as f:
            for line in f:
                all_data.append(json.loads(line.strip()))
        generated_count = len(all_data)
        print(f"✅ Đã có {generated_count} items, tiếp tục tạo thêm...\n")
    
    # Tạo dữ liệu theo batch
    while generated_count < total_items:
        items_needed = min(batch_size, total_items - generated_count)
        
        print(f"🔄 Batch {batch_num}: Tạo {items_needed} items...")
        
        # Gọi API để tạo dữ liệu
        new_items = generate_nli_data_batch(items_needed)
        
        if new_items:
            # Thêm ID cho các items mới
            for item in new_items:
                item['id'] = generated_count + 1
                all_data.append(item)
                generated_count += 1
                
                if generated_count >= total_items:
                    break
            
            # GHI FILE SAU MỖI BATCH
            with open(output_file, 'w', encoding='utf-8') as f_out:
                for item in all_data:
                    f_out.write(json.dumps(item, ensure_ascii=False) + '\n')
            
            print(f"  💾 Đã lưu vào file")
            print(f"  📊 Tiến độ: {generated_count}/{total_items} items")
            
            # Hiển thị ví dụ
            if new_items:
                sample = new_items[0]
                print(f"  📝 Ví dụ:")
                print(f"     Premise: {sample['premise'][:60]}...")
                print(f"     Hypothesis: {sample['hypothesis'][:60]}...")
                print(f"     Label: {sample['label']}\n")
        else:
            print(f"  ⚠️  Batch này không tạo được dữ liệu, thử lại...\n")
        
        batch_num += 1
        
        # Rate limiting
        if generated_count < total_items:
            time.sleep(4)
    
    print(f"\n{'='*60}")
    print(f"✅ HOÀN TẤT!")
    print(f"📝 Tổng số items: {generated_count}")
    print(f"📁 File output: {output_file}")
    print(f"{'='*60}\n")
    
    # Thống kê label
    label_counts = {'contradiction': 0, 'entailment': 0, 'neutral': 0}
    for item in all_data:
        label_counts[item['label']] += 1
    
    print("📊 Phân bố label:")
    for label, count in label_counts.items():
        percentage = (count / len(all_data)) * 100
        print(f"   {label}: {count} ({percentage:.1f}%)")

if __name__ == "__main__":
    output_file = r"c:\Lit\FinalProject\nlp\nli_vi_new_generated.jsonl"
    
    # Kiểm tra API key
    if not os.getenv("GEMINI_API_KEY"):
        print("⚠️  CẢNH BÁO: Chưa set GEMINI_API_KEY!")
        print("\n📖 Cách lấy API key:")
        print("   1. Truy cập: https://aistudio.google.com/app/apikey")
        print("   2. Đăng nhập Google account")
        print("   3. Click 'Create API Key'")
        print("   4. Copy API key")
        print("\n🔧 Cách set:")
        print("   Windows: $env:GEMINI_API_KEY='your-api-key-here'")
        print("   Linux/Mac: export GEMINI_API_KEY='your-api-key-here'")
        print()
        response = input("Bạn có muốn nhập API key ngay bây giờ? (y/n): ")
        if response.lower() == 'y':
            api_key = input("Nhập Gemini API key: ").strip()
            os.environ["GEMINI_API_KEY"] = api_key
            genai.configure(api_key=api_key)
        else:
            print("❌ Thoát chương trình.")
            exit(1)
    
    print("\n🚀 Bắt đầu tạo dataset NLI với Gemini AI...\n")
    
    # Nhập số lượng dữ liệu muốn tạo
    try:
        total = input("Số lượng mẫu muốn tạo (mặc định 1000): ").strip()
        total_items = int(total) if total else 1000
    except:
        total_items = 1000
    
    print(f"\n📌 Sẽ tạo {total_items} mẫu dữ liệu NLI")
    print(f"📁 File output: {output_file}\n")
    
    confirm = input("Bắt đầu? (y/n): ")
    if confirm.lower() == 'y':
        generate_nli_dataset(output_file, total_items=total_items, batch_size=50)
    else:
        print("❌ Đã hủy.")
