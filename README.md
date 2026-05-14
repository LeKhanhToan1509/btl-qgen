# VietQGen - Vietnamese Question Generator

Hệ thống tự động sinh câu hỏi trắc nghiệm (MCQ) từ văn bản tiếng Việt.

**API Server**: FastAPI  
**Models**: ViT5 fine-tuned + GPT-4o-mini (fallback)

## Demo Nhanh

```bash
# 1. Clone & cài đặt
git clone https://github.com/LeKhanhToan1509/btl-qgen.git
cd btl-qgen
pip install -r requirements.txt

# 2. Cấu hình OpenAI API (khuyến nghị)
cp .env.example .env
# Sửa .env: OPENAI_API_KEY=sk-your-key

# 3. Chạy server
python server.py

# 4. Test API
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"input_text": "Python là ngôn ngữ lập trình bậc cao...", "max_questions": 3}'
```

## Mục Lục

- [Tổng Quan](#tổng-quan)
- [Cài Đặt](#cài-đặt)
- [Cấu Hình](#cấu-hình)
- [Chạy Server](#chạy-server)
- [API Documentation](#api-documentation)
- [Kiến Trúc](#kiến-trúc)
- [Fine-tuning](#fine-tuning)

---

## Tổng Quan

VietQGen sử dụng 2 phương pháp sinh câu hỏi:

| Model | Ưu điểm | Nhược điểm |
|-------|---------|------------|
| **GPT-4o-mini** | Chất lượng cao, linh hoạt | Cần API key, tốn phí |
| **ViT5 fine-tuned** | Miễn phí, chạy offline | Cần GPU, chất lượng thấp hơn |

**Flow xử lý:**
```
Input Text → Answer Extraction → Question Generation → Distractor Generation → MCQ Output
```

---

## Cài Đặt

### Yêu Cầu Hệ Thống

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python | 3.10+ | 3.11+ |
| RAM | 4GB | 8GB+ |
| GPU | - | CUDA 11.8+ (cho ViT5) |

### Bước 1: Clone Repository

```bash
git clone https://github.com/LeKhanhToan1509/btl-qgen.git
cd VietQGen
```

### Bước 2: Tạo Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### Bước 3: Cài Đặt Dependencies

```bash
pip install -r requirements.txt
```

**Lưu ý cho Windows:**
- `pyaudio` có thể cần cài thêm: `pip install pipwin && pipwin install pyaudio`
- Nếu không cần speech recognition, comment dòng `pyaudio` trong requirements.txt

### Bước 4: Tải Model (Optional - chỉ cần nếu dùng ViT5 offline)

Model files không có trong repo (quá lớn). Tải từ Google Drive:

```bash
# Tải ViT5 fine-tuned model (~862MB)
# Link: [Google Drive - vit5-qg-output.zip]
# Giải nén vào thư mục vit5-qg-output/

# Tải Word2Vec Vietnamese (~1.8GB)
# Link: [Google Drive - vi_word2vec.zip]
# Giải nén vào thư mục data/
```

**Hoặc dùng GPT (khuyến nghị):** Không cần tải model, chỉ cần `OPENAI_API_KEY` trong `.env`

---

## Cấu Hình

### File .env

```bash
cp .env.example .env
```

Sửa file `.env`:

```env
# OpenAI API Key (BẮT BUỘC nếu dùng GPT)
OPENAI_API_KEY=sk-proj-xxxxxxxxxxxx

# Server config
HOST=0.0.0.0
PORT=8000
```

**Lấy OpenAI API Key:**
1. Đăng ký tại https://platform.openai.com
2. Vào API Keys → Create new secret key
3. Copy key và paste vào `.env`

### Các Mode Hoạt Động

| Mode | Cần API Key | Cần GPU | Chất lượng |
|------|-------------|---------|------------|
| GPT only | Yes | No | Cao |
| ViT5 only | No | Khuyến nghị | Trung bình |
| Hybrid (default) | Optional | Optional | Tự động chọn tốt nhất |

---

## Chạy Server

### FastAPI Server (Khuyến nghị)

```bash
# Development mode (auto-reload)
python server.py

# Hoặc dùng uvicorn trực tiếp
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

Server chạy tại: http://localhost:8000

**Swagger UI**: http://localhost:8000/docs  
**ReDoc**: http://localhost:8000/redoc

### Streamlit Web App (Demo UI)

```bash
streamlit run app.py
```

Mở browser tại: http://localhost:8501

---

## API Documentation

### Base URL

```
http://localhost:8000
```

### Endpoints

#### 1. Health Check

```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "vit5_loaded": true,
  "gpt_available": true,
  "word2vec_loaded": true
}
```

#### 2. Generate Quiz (Auto)

```http
POST /api/generate
Content-Type: application/json
```

**Request Body:**
```json
{
  "input_text": "Python là ngôn ngữ lập trình bậc cao, được thiết kế bởi Guido van Rossum năm 1991. Python nổi tiếng với cú pháp đơn giản, dễ đọc.",
  "max_questions": 5,
  "difficulty": "medium",
  "use_gpt": true
}
```

**Parameters:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `input_text` | string | Yes | - | Văn bản đầu vào (min 50 chars) |
| `max_questions` | int | No | 5 | Số câu hỏi (1-10) |
| `difficulty` | string | No | "medium" | easy/medium/hard |
| `use_gpt` | bool | No | true | Ưu tiên GPT nếu có API key |

**Response:**
```json
{
  "success": true,
  "questions": [
    {
      "id": 1,
      "question": "Ai là người thiết kế ngôn ngữ Python?",
      "options": [
        {"label": "A", "text": "Linus Torvalds", "is_correct": false},
        {"label": "B", "text": "Guido van Rossum", "is_correct": true},
        {"label": "C", "text": "James Gosling", "is_correct": false},
        {"label": "D", "text": "Dennis Ritchie", "is_correct": false}
      ],
      "correct_answer": "B",
      "explanation": "Python được thiết kế bởi Guido van Rossum năm 1991.",
      "context": "Python là ngôn ngữ lập trình..."
    }
  ],
  "total_questions": 5,
  "time_taken": 2.34,
  "model_used": "gpt-4o-mini"
}
```

#### 3. Generate Quiz (GPT Only)

```http
POST /api/generate/gpt
```

Chỉ sử dụng GPT. Yêu cầu `OPENAI_API_KEY` trong `.env`.

#### 4. Generate Quiz (ViT5 Only)

```http
POST /api/generate/vit5
```

Chỉ sử dụng ViT5 local. Không cần API key.

### Error Responses

```json
{
  "detail": "Error message here"
}
```

| Status Code | Description |
|-------------|-------------|
| 400 | Bad Request (missing API key, invalid input) |
| 422 | Validation Error (invalid parameters) |
| 500 | Internal Server Error |

### Example: cURL

```bash
# Generate quiz với GPT
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "input_text": "Trường Đại học Bách khoa Hà Nội được thành lập năm 1956. Đây là một trong những trường đại học kỹ thuật hàng đầu Việt Nam với hơn 45.000 sinh viên.",
    "max_questions": 3,
    "difficulty": "easy"
  }'
```

### Example: Python

```python
import requests

response = requests.post(
    "http://localhost:8000/api/generate",
    json={
        "input_text": "Machine Learning là một nhánh của AI...",
        "max_questions": 5,
        "difficulty": "medium"
    }
)

data = response.json()
for q in data["questions"]:
    print(f"Q: {q['question']}")
    for opt in q["options"]:
        mark = "✓" if opt["is_correct"] else " "
        print(f"  [{mark}] {opt['label']}. {opt['text']}")
    print()
```

### Example: JavaScript

```javascript
const response = await fetch("http://localhost:8000/api/generate", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    input_text: "Python là ngôn ngữ lập trình...",
    max_questions: 5
  })
});

const data = await response.json();
console.log(data.questions);
```

---

## Kiến Trúc

```
VietQGen/
├── server.py                 # FastAPI server (MAIN)
├── app.py                    # Streamlit Web UI
├── requirements.txt
├── .env.example
│
├── vietqgen/                 # Core module
│   ├── __init__.py
│   ├── main.py              # VietQGen class
│   ├── mcq.py               # Word2Vec distractors
│   ├── answer_extractor.py  # NER + patterns
│   └── config.py
│
├── vit5-qg-output/          # Fine-tuned ViT5 model
│   ├── model.safetensors    # Model weights (862MB)
│   ├── tokenizer.json
│   └── config.json
│
├── data/
│   ├── vi_word2vec.kv       # Word2Vec (1.8GB)
│   └── stop_words.txt
│
└── finetune/
    ├── finetune.ipynb       # Training notebook
    └── config.py
```

### Flow Chi Tiết

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT TEXT                                │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Layer 1: Sentence Tokenization (underthesea)                   │
│  - Split text into sentences                                     │
│  - Filter short sentences                                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Layer 2: Answer Extraction                                      │
│  - NER: Named entities (người, địa điểm, tổ chức)               │
│  - Patterns: Số liệu, năm, đơn vị                               │
│  - POS: Noun phrases                                             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Layer 3: Question Generation                                    │
│  ┌─────────────┐    OR    ┌─────────────┐                       │
│  │  GPT-4o     │          │  ViT5       │                       │
│  │  (API)      │          │  (Local)    │                       │
│  └─────────────┘          └─────────────┘                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Layer 4: Distractor Generation                                  │
│  - Word2Vec similarity (2M+ Vietnamese words)                   │
│  - Numeric variation for numbers                                 │
│  - Domain database fallback                                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                        MCQ OUTPUT                                │
│  { question, options: [A, B, C, D], correct_answer, ... }       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Fine-tuning

### Dataset

**UIT-ViQuAD2.0** - Vietnamese Question Answering Dataset
- Training: 19,236 samples
- Validation: 2,653 samples
- Source: `taidng/UIT-ViQuAD2.0`

### Training

```bash
# Mở Jupyter notebook
jupyter notebook finetune/finetune.ipynb
```

**Hyperparameters:**
- Base model: `VietAI/vit5-base`
- Epochs: 5
- Batch size: 4 × 4 (gradient accumulation)
- Learning rate: 3e-5
- Max input: 512 tokens
- Max output: 64 tokens

### Input/Output Format

```
Input:  "generate question: {context} answer: {answer}"
Output: "{question}"
```

---

## Troubleshooting

### Lỗi: "OPENAI_API_KEY not configured"

```bash
# Tạo file .env
cp .env.example .env

# Sửa file .env, thêm API key
OPENAI_API_KEY=sk-proj-xxxxx
```

### Lỗi: "ViT5 model not loaded"

Model quá lớn hoặc không đủ RAM. Giải pháp:
1. Dùng GPT thay vì ViT5: set `use_gpt=true`
2. Tăng RAM hoặc dùng GPU

### Lỗi: "torch not compiled with CUDA"

Cài lại PyTorch với CUDA:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Lỗi: "No module named 'underthesea'"

```bash
pip install underthesea
```

---

## Tác Giả

- **Sinh viên**: [Họ và tên]
- **MSSV**: [Mã số sinh viên]
- **Lớp**: [Tên lớp]
- **Trường**: Học viện Công nghệ Bưu chính Viễn thông (PTIT)

---

## License

MIT License
