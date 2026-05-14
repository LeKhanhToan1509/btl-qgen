"""
VietQGen FastAPI Server
API server sinh câu hỏi trắc nghiệm từ văn bản tiếng Việt
"""

import os
import time
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# Pydantic Models
# ============================================================================

class QuizRequest(BaseModel):
    """Request body cho API sinh quiz"""
    input_text: str = Field(..., min_length=50, description="Văn bản đầu vào (tối thiểu 50 ký tự)")
    max_questions: int = Field(default=5, ge=1, le=10, description="Số câu hỏi tối đa")
    difficulty: str = Field(default="medium", description="Độ khó: easy, medium, hard")
    use_gpt: bool = Field(default=True, description="Sử dụng GPT để sinh câu hỏi")

class QuizOption(BaseModel):
    """Một lựa chọn trong câu hỏi"""
    label: str
    text: str
    is_correct: bool

class QuizQuestion(BaseModel):
    """Một câu hỏi trắc nghiệm"""
    id: int
    question: str
    options: List[QuizOption]
    correct_answer: str
    explanation: Optional[str] = None
    context: Optional[str] = None

class QuizResponse(BaseModel):
    """Response trả về từ API"""
    success: bool
    questions: List[QuizQuestion]
    total_questions: int
    time_taken: float
    model_used: str
    error: Optional[str] = None

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    vit5_loaded: bool
    gpt_available: bool
    word2vec_loaded: bool


# ============================================================================
# Quiz Generator Service
# ============================================================================

class QuizGeneratorService:
    """Service sinh câu hỏi - hỗ trợ cả ViT5 và GPT"""

    def __init__(self):
        self.vit5_generator = None
        self.openai_client = None
        self.word2vec_loaded = False

    def initialize(self):
        """Load models khi server start"""
        # Try load ViT5
        try:
            from vietqgen import VietQGen
            self.vit5_generator = VietQGen(use_qa_extraction=True)
            self.word2vec_loaded = self.vit5_generator.mcq.word2vec is not None
            print("ViT5 model loaded!")
        except Exception as e:
            print(f"Warning: Could not load ViT5: {e}")

        # Try load OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                from openai import OpenAI
                self.openai_client = OpenAI(api_key=api_key)
                print("OpenAI client initialized!")
            except Exception as e:
                print(f"Warning: Could not initialize OpenAI: {e}")

    def generate_with_gpt(
        self,
        text: str,
        num_questions: int = 5,
        difficulty: str = "medium"
    ) -> List[dict]:
        """Sinh câu hỏi sử dụng GPT"""
        if not self.openai_client:
            raise ValueError("OpenAI API key not configured")

        difficulty_map = {
            "easy": "dễ (kiến thức cơ bản, nhận biết)",
            "medium": "trung bình (hiểu và vận dụng)",
            "hard": "khó (phân tích, đánh giá, suy luận)"
        }
        diff_desc = difficulty_map.get(difficulty, difficulty_map["medium"])

        prompt = f"""Bạn là giáo viên chuyên tạo đề thi trắc nghiệm.
Hãy tạo {num_questions} câu hỏi trắc nghiệm từ nội dung sau.

NỘI DUNG:
{text}

YÊU CẦU:
- Tạo đúng {num_questions} câu hỏi
- Độ khó: {diff_desc}
- Mỗi câu có 4 lựa chọn A, B, C, D
- Chỉ 1 đáp án đúng
- Câu hỏi bám sát nội dung, không hỏi ngoài phạm vi
- Đáp án nhiễu phải hợp lý, không quá dễ loại

Trả về JSON với format (QUAN TRỌNG: chỉ trả JSON, không thêm text):
[
  {{
    "question": "Câu hỏi?",
    "options": {{
      "A": "Lựa chọn A",
      "B": "Lựa chọn B",
      "C": "Lựa chọn C",
      "D": "Lựa chọn D"
    }},
    "correct_answer": "A",
    "explanation": "Giải thích ngắn"
  }}
]"""

        response = self.openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Bạn là trợ lý tạo câu hỏi trắc nghiệm. Luôn trả về JSON hợp lệ."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            response_format={"type": "json_object"}
        )

        import json
        content = response.choices[0].message.content

        # Parse JSON
        try:
            data = json.loads(content)
            # Handle both array and object with "questions" key
            if isinstance(data, list):
                questions_raw = data
            elif isinstance(data, dict) and "questions" in data:
                questions_raw = data["questions"]
            else:
                questions_raw = [data]
        except json.JSONDecodeError:
            # Try to extract JSON array from content
            import re
            match = re.search(r'\[[\s\S]*\]', content)
            if match:
                questions_raw = json.loads(match.group())
            else:
                raise ValueError("Could not parse GPT response as JSON")

        # Convert to standard format
        questions = []
        for i, q in enumerate(questions_raw[:num_questions]):
            options = q.get("options", {})
            correct = q.get("correct_answer", "A")

            questions.append({
                "id": i + 1,
                "question": q.get("question", ""),
                "options": [
                    {"label": "A", "text": options.get("A", ""), "is_correct": correct == "A"},
                    {"label": "B", "text": options.get("B", ""), "is_correct": correct == "B"},
                    {"label": "C", "text": options.get("C", ""), "is_correct": correct == "C"},
                    {"label": "D", "text": options.get("D", ""), "is_correct": correct == "D"},
                ],
                "correct_answer": correct,
                "explanation": q.get("explanation", ""),
                "context": text[:200] + "..." if len(text) > 200 else text
            })

        return questions

    def generate_with_vit5(
        self,
        text: str,
        num_questions: int = 5
    ) -> List[dict]:
        """Sinh câu hỏi sử dụng ViT5 local"""
        if not self.vit5_generator:
            raise ValueError("ViT5 model not loaded")

        result = self.vit5_generator.predict_mcq({
            "input_text": text,
            "max_questions": num_questions
        })

        questions = []
        for q in result.get("questions", []):
            options = q.get("options", [])
            correct_idx = q.get("correct_index", 0)

            # Ensure we have 4 options
            while len(options) < 4:
                options.append(f"Không xác định {len(options) + 1}")

            questions.append({
                "id": q.get("id", len(questions) + 1),
                "question": q.get("question", ""),
                "options": [
                    {"label": chr(65 + i), "text": opt, "is_correct": i == correct_idx}
                    for i, opt in enumerate(options[:4])
                ],
                "correct_answer": chr(65 + correct_idx),
                "explanation": "",
                "context": q.get("context", "")
            })

        return questions

    def generate(
        self,
        text: str,
        num_questions: int = 5,
        difficulty: str = "medium",
        use_gpt: bool = True
    ) -> tuple[List[dict], str]:
        """
        Sinh câu hỏi - ưu tiên GPT nếu có API key

        Returns:
            (questions, model_used)
        """
        # Try GPT first if requested and available
        if use_gpt and self.openai_client:
            try:
                questions = self.generate_with_gpt(text, num_questions, difficulty)
                return questions, "gpt-4o-mini"
            except Exception as e:
                print(f"GPT failed: {e}, falling back to ViT5")

        # Fallback to ViT5
        if self.vit5_generator:
            try:
                questions = self.generate_with_vit5(text, num_questions)
                return questions, "vit5-finetuned"
            except Exception as e:
                print(f"ViT5 failed: {e}")

        raise ValueError("No model available for question generation")


# ============================================================================
# FastAPI App
# ============================================================================

# Global service instance
quiz_service = QuizGeneratorService()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    # Startup
    print("=" * 50)
    print("Starting VietQGen Server...")
    print("=" * 50)
    quiz_service.initialize()
    print("=" * 50)
    print("Server ready!")
    print("=" * 50)
    yield
    # Shutdown
    print("Shutting down...")

app = FastAPI(
    title="VietQGen API",
    description="API sinh câu hỏi trắc nghiệm từ văn bản tiếng Việt",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "VietQGen API - Sinh câu hỏi trắc nghiệm tiếng Việt",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        vit5_loaded=quiz_service.vit5_generator is not None,
        gpt_available=quiz_service.openai_client is not None,
        word2vec_loaded=quiz_service.word2vec_loaded
    )


@app.post("/api/generate", response_model=QuizResponse)
async def generate_quiz(request: QuizRequest):
    """
    Sinh câu hỏi trắc nghiệm từ văn bản

    - **input_text**: Văn bản đầu vào (tối thiểu 50 ký tự)
    - **max_questions**: Số câu hỏi tối đa (1-10, mặc định 5)
    - **difficulty**: Độ khó (easy/medium/hard)
    - **use_gpt**: Sử dụng GPT (mặc định True, fallback sang ViT5 nếu không có API key)
    """
    start_time = time.time()

    try:
        questions, model_used = quiz_service.generate(
            text=request.input_text,
            num_questions=request.max_questions,
            difficulty=request.difficulty,
            use_gpt=request.use_gpt
        )

        return QuizResponse(
            success=True,
            questions=[QuizQuestion(**q) for q in questions],
            total_questions=len(questions),
            time_taken=round(time.time() - start_time, 2),
            model_used=model_used
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate/gpt", response_model=QuizResponse)
async def generate_quiz_gpt(request: QuizRequest):
    """Sinh câu hỏi chỉ sử dụng GPT (yêu cầu OPENAI_API_KEY)"""
    if not quiz_service.openai_client:
        raise HTTPException(
            status_code=400,
            detail="OPENAI_API_KEY not configured. Set it in .env file."
        )

    start_time = time.time()

    try:
        questions = quiz_service.generate_with_gpt(
            text=request.input_text,
            num_questions=request.max_questions,
            difficulty=request.difficulty
        )

        return QuizResponse(
            success=True,
            questions=[QuizQuestion(**q) for q in questions],
            total_questions=len(questions),
            time_taken=round(time.time() - start_time, 2),
            model_used="gpt-4o-mini"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate/vit5", response_model=QuizResponse)
async def generate_quiz_vit5(request: QuizRequest):
    """Sinh câu hỏi chỉ sử dụng ViT5 local (không cần API key)"""
    if not quiz_service.vit5_generator:
        raise HTTPException(
            status_code=400,
            detail="ViT5 model not loaded"
        )

    start_time = time.time()

    try:
        questions = quiz_service.generate_with_vit5(
            text=request.input_text,
            num_questions=request.max_questions
        )

        return QuizResponse(
            success=True,
            questions=[QuizQuestion(**q) for q in questions],
            total_questions=len(questions),
            time_taken=round(time.time() - start_time, 2),
            model_used="vit5-finetuned"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
