import csv
import os
from openai import OpenAI
import time
import json

# Khởi tạo OpenAI client (sẽ được set sau khi kiểm tra API key)
client = None

def check_and_fix_labels_batch(items, batch_size=50):
    """Sử dụng OpenAI GPT để kiểm tra và sửa nhãn sai"""
    
    batch_prompt = """Bạn là chuyên gia phân tích Natural Language Inference (NLI) tiếng Việt.

Tôi sẽ cung cấp danh sách các cặp premise-hypothesis-label. Nhiệm vụ của bạn:
1. Kiểm tra xem label có CHÍNH XÁC không
2. Nếu SAI, đưa ra label đúng và giải thích ngắn gọn

Quy tắc NLI:
- "contradiction": hypothesis MÂU THUẪN trực tiếp với premise
- "entailment": hypothesis có thể SUY RA chắc chắn từ premise
- "neutral": KHÔNG ĐỦ THÔNG TIN để xác định (không mâu thuẫn, không suy ra được)

Danh sách cần kiểm tra:
"""
    
    for idx, item in enumerate(items, 1):
        batch_prompt += f"\n{idx}. Premise: {item['premise']}\n   Hypothesis: {item['hypothesis']}\n   Label hiện tại: {item['label']}\n"
    
    batch_prompt += """\n\nTrả lời theo format JSON array với key "results". Mỗi phần tử gồm:
- "index": số thứ tự (1-based)
- "is_correct": true/false
- "correct_label": label đúng (nếu sai)
- "reason": giải thích ngắn (nếu sai)

Ví dụ:
{
  "results": [
    {"index": 1, "is_correct": true},
    {"index": 2, "is_correct": false, "correct_label": "neutral", "reason": "Không đủ thông tin để khẳng định hypothesis từ premise"}
  ]
}

Chỉ trả JSON, không giải thích thêm:"""

    try:
        response = client.chat.completions.create(
            model="GPT-5 nano",  # Model rẻ và nhanh
            messages=[
                {"role": "system", "content": "Bạn là chuyên gia phân tích NLI tiếng Việt. Trả lời chính xác theo format JSON."},
                {"role": "user", "content": batch_prompt}
            ],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        
        # Parse JSON response
        response_text = response.choices[0].message.content.strip()
        result = json.loads(response_text)
        results = result.get('results', [])
        
        return results
    
    except Exception as e:
        print(f"  ❌ Lỗi API: {e}")
        return []

def verify_and_fix_labels(input_file, output_file, batch_size=30):
    """Đọc CSV, kiểm tra và sửa nhãn sai"""
    
    print(f"📂 Đọc file: {input_file}\n")
    
    # Đọc toàn bộ dữ liệu
    all_data = []
    with open(input_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_data.append(row)
    
    total_count = len(all_data)
    print(f"📊 Tổng số dòng: {total_count}")
    print(f"📦 Batch size: {batch_size} items/request")
    print(f"🔢 Số request cần: ~{(total_count + batch_size - 1) // batch_size}\n")
    
    fixed_count = 0
    checked_count = 0
    errors_log = []
    
    # Xử lý theo batch
    for batch_idx in range(0, total_count, batch_size):
        batch_items = all_data[batch_idx:batch_idx + batch_size]
        batch_num = batch_idx // batch_size + 1
        
        print(f"🔄 Batch {batch_num}: Kiểm tra {len(batch_items)} items...")
        
        # Gọi API
        results = check_and_fix_labels_batch(batch_items, batch_size)
        
        if results:
            # Áp dụng kết quả
            batch_fixed = 0
            for result in results:
                idx = result.get('index', 0) - 1  # Convert to 0-based
                if 0 <= idx < len(batch_items):
                    if not result.get('is_correct', True):
                        original_label = batch_items[idx]['label']
                        new_label = result.get('correct_label', original_label)
                        reason = result.get('reason', '')
                        
                        # Cập nhật label
                        all_data[batch_idx + idx]['label'] = new_label
                        fixed_count += 1
                        batch_fixed += 1
                        
                        # Log lỗi
                        error_info = {
                            'row': batch_idx + idx + 2,
                            'premise': batch_items[idx]['premise'][:50],
                            'hypothesis': batch_items[idx]['hypothesis'][:50],
                            'old_label': original_label,
                            'new_label': new_label,
                            'reason': reason
                        }
                        errors_log.append(error_info)
                        
                        print(f"  🔧 Dòng {batch_idx + idx + 2}: {original_label} → {new_label}")
                        print(f"     Premise: {batch_items[idx]['premise'][:60]}...")
                        print(f"     Lý do: {reason}")
            
            checked_count += len(batch_items)
            
            if batch_fixed == 0:
                print(f"  ✅ Batch này không có lỗi")
            else:
                print(f"  ✅ Đã sửa {batch_fixed} nhãn trong batch này")
            
            print(f"  📊 Tiến độ: {checked_count}/{total_count} ({fixed_count} đã sửa)\n")
            
            # Lưu file sau mỗi batch
            with open(output_file, 'w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['premise', 'hypothesis', 'label'])
                writer.writeheader()
                writer.writerows(all_data)
            
            print(f"  💾 Đã lưu file\n")
        
        # Rate limiting (tránh vượt quota)
        if checked_count < total_count:
            time.sleep(1)
    
    print(f"\n{'='*60}")
    print(f"✅ HOÀN TẤT!")
    print(f"📝 Tổng số dòng kiểm tra: {total_count}")
    print(f"🔧 Số nhãn đã sửa: {fixed_count}")
    print(f"✨ Tỷ lệ chính xác ban đầu: {((total_count - fixed_count) / total_count * 100):.2f}%")
    print(f"📁 File output: {output_file}")
    print(f"{'='*60}")
    
    # Lưu log các lỗi đã sửa
    if errors_log:
        log_file = output_file.replace('.csv', '_errors_log.json')
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(errors_log, f, ensure_ascii=False, indent=2)
        print(f"\n📋 Log chi tiết các lỗi đã lưu tại: {log_file}")

if __name__ == "__main__":
    input_file = r"c:\Lit\FinalProject\nlp\nli_vi_data_v2.csv"
    output_file = r"c:\Lit\FinalProject\nlp\nli_vi_data_v2_fixed.csv"
    
    # Kiểm tra API key
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  CẢNH BÁO: Chưa set OPENAI_API_KEY!")
        print("\n📖 Cách lấy API key:")
        print("   1. Truy cập: https://platform.openai.com/api-keys")
        print("   2. Đăng nhập OpenAI account")
        print("   3. Click 'Create new secret key'")
        print("   4. Copy API key")
        print("\n🔧 Cách set:")
        print("   Windows: $env:OPENAI_API_KEY='sk-...'")
        print("   Linux/Mac: export OPENAI_API_KEY='sk-...'")
        print()
        response = input("Bạn có muốn nhập API key ngay bây giờ? (y/n): ")
        if response.lower() == 'y':
            api_key = input("Nhập OpenAI API key: ").strip()
            os.environ["OPENAI_API_KEY"] = api_key
            client = OpenAI(api_key=api_key)
        else:
            print("❌ Thoát chương trình.")
            exit(1)
    
    print("\n🚀 Bắt đầu kiểm tra và sửa nhãn với OpenAI GPT-4o-mini...\n")
    print(f"💰 Chi phí ước tính: ~${(98245 / 30) * 0.001:.2f} USD\n")
    
    confirm = input(f"Kiểm tra file: {input_file}\nBắt đầu? (y/n): ")
    if confirm.lower() == 'y':
        verify_and_fix_labels(input_file, output_file, batch_size=30)
    else:
        print("❌ Đã hủy.")
