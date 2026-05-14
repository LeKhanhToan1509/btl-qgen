"""
Vietnamese Question Generator
Sinh câu hỏi MCQ từ văn bản tiếng Việt

Architecture:
- Layer 1: Sentence tokenization (underthesea)
- Layer 2: Answer extraction (NER + patterns)
- Layer 3: Question generation (ViT5 fine-tuned)
- Layer 4: Distractor generation (ViT5 hoặc Word2Vec fallback)
"""

import re
import random
import time
from typing import Dict, List, Any

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from .mcq import VietnameseMCQ
from .answer_extractor import ViT5AnswerExtractor
from .config import QUESTION_GEN_MODEL, DEFAULT_MAX_QUESTIONS, DEFAULT_NUM_DISTRACTORS


class VietQGen:
    """Vietnamese Question Generator"""

    def __init__(
        self,
        model_name: str = None,
        word2vec_path: str = None,
        device: str = None,
        use_qa_extraction: bool = True,
        use_vit5_distractors: bool = False  # Disabled - ViT5-base chưa fine-tune
    ):
        """
        Args:
            model_name: Path to QG model (default: vit5-qg-output)
            word2vec_path: Path to Word2Vec for distractors (fallback)
            device: 'cuda' or 'cpu'
            use_qa_extraction: Use patterns for answer extraction
            use_vit5_distractors: Use ViT5 to generate distractors (recommended)
        """
        print("=" * 50)
        print("Initializing VietQGen")
        print("=" * 50)

        # Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        print(f"Device: {self.device}")

        # Load QG model (Layer 3)
        model_name = model_name or QUESTION_GEN_MODEL
        print(f"Loading QG model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        # MCQ processor (Layer 1, Word2Vec fallback)
        self.mcq = VietnameseMCQ(word2vec_path=word2vec_path)

        # Answer extractor (Layer 2)
        self.use_qa_extraction = use_qa_extraction
        self.answer_extractor = ViT5AnswerExtractor(device=str(self.device))

        # ViT5 Distractor Generator (Layer 4)
        self.use_vit5_distractors = use_vit5_distractors
        self.dist_tokenizer = None
        self.dist_model = None

        if use_vit5_distractors:
            print("Loading ViT5 for distractor generation...")
            self.dist_tokenizer = AutoTokenizer.from_pretrained("VietAI/vit5-base")
            self.dist_model = AutoModelForSeq2SeqLM.from_pretrained("VietAI/vit5-base")
            self.dist_model.to(self.device)
            self.dist_model.eval()

        print("=" * 50)
        print("Ready!")
        print("=" * 50)

    def generate_question(self, context: str, answer: str) -> str:
        """
        Layer 3: Generate question from context + answer

        Input:  "generate question: {context} answer: {answer}"
        Output: "Câu hỏi?"
        """
        input_text = f"generate question: {context} answer: {answer}"

        encoding = self.tokenizer(
            input_text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=128,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=2
            )

        question = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return question.strip()

    def generate_distractors_vit5(self, context: str, question: str, answer: str, num: int = 3) -> List[str]:
        """
        Layer 4: Generate distractors using ViT5

        Sinh các đáp án sai liên quan đến ngữ cảnh
        """
        if not self.dist_model:
            return []

        prompt = f"""Ngữ cảnh: {context}

Câu hỏi: {question}
Đáp án đúng: {answer}

Tạo {num} đáp án sai hợp lý cho câu hỏi trắc nghiệm trên. Các đáp án sai phải:
- Liên quan đến ngữ cảnh
- Có vẻ hợp lý nhưng sai
- Khác với đáp án đúng

Các đáp án sai:
1."""

        encoding = self.dist_tokenizer(
            prompt,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = self.dist_model.generate(
                input_ids=encoding["input_ids"].to(self.device),
                attention_mask=encoding["attention_mask"].to(self.device),
                max_length=150,
                num_beams=4,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                no_repeat_ngram_size=2
            )

        output = self.dist_tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Parse distractors
        distractors = []
        answer_lower = answer.lower().strip()

        # Split by newlines or numbers
        lines = re.split(r'\n|(?=\d+[\.\)])', output)
        for line in lines:
            # Remove numbering
            clean = re.sub(r'^[\d\.\-\•\*\)]+\s*', '', line.strip()).strip()

            # Validate
            if clean and len(clean) > 2 and clean.lower() != answer_lower:
                # Skip if too similar to answer
                if clean.lower() not in answer_lower and answer_lower not in clean.lower():
                    distractors.append(clean)

        # If not enough, try splitting by comma
        if len(distractors) < num:
            for part in output.split(','):
                clean = re.sub(r'^[\d\.\-\•\*\)]+\s*', '', part.strip()).strip()
                if clean and len(clean) > 2 and clean.lower() != answer_lower:
                    if clean not in distractors:
                        distractors.append(clean)

        return distractors[:num]

    def get_distractors(self, context: str, question: str, answer: str, num: int = 3) -> List[str]:
        """
        Get distractors - try ViT5 first, fallback to Word2Vec
        """
        distractors = []

        # Try ViT5 first
        if self.use_vit5_distractors:
            distractors = self.generate_distractors_vit5(context, question, answer, num)

        # Fallback to Word2Vec if not enough
        if len(distractors) < num:
            needed = num - len(distractors)
            w2v_distractors = self.mcq.get_distractors(answer, needed)
            distractors.extend(w2v_distractors)

        return distractors[:num]

    def predict_mcq(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Full pipeline: Text -> MCQ Questions

        Args:
            payload: {
                "input_text": "Văn bản...",
                "max_questions": 5
            }

        Returns:
            {
                "questions": [...],
                "total_questions": N,
                "time_taken": X.XX
            }
        """
        start_time = time.time()

        text = payload.get("input_text", "")
        max_questions = payload.get("max_questions", DEFAULT_MAX_QUESTIONS)

        if not text:
            return {"questions": [], "error": "input_text is required"}

        # Layer 1: Tokenize sentences
        sentences = self.mcq.tokenize_sentences(text)
        if not sentences:
            return {"questions": [], "error": "No valid sentences"}

        # Layer 2: Extract answers using improved patterns
        answer_spans = self.answer_extractor.extract_with_patterns(
            text, sentences, max_answers=max_questions * 2
        )
        # Convert to dict format
        keyword_context = {span.text: span.context for span in answer_spans}

        if not keyword_context:
            return {"questions": [], "error": "No answers found"}

        # Generate questions
        questions = []
        used_contexts = set()

        for answer, context in keyword_context.items():
            if len(questions) >= max_questions:
                break

            # Skip duplicate contexts
            if context in used_contexts:
                continue

            try:
                # Layer 3: Generate question
                question_text = self.generate_question(context, answer)
                if not question_text or len(question_text) < 5:
                    continue

                # Layer 4: Generate distractors using ViT5 (với context)
                distractors = self.get_distractors(
                    context, question_text, answer, DEFAULT_NUM_DISTRACTORS
                )

                # Shuffle options
                all_options = [answer] + distractors
                random.shuffle(all_options)
                correct_index = all_options.index(answer)

                questions.append({
                    "id": len(questions) + 1,
                    "question": question_text,
                    "answer": answer,
                    "options": all_options,
                    "correct_index": correct_index,
                    "context": context,
                    "type": "MCQ"
                })

                used_contexts.add(context)

            except Exception as e:
                print(f"Error: {e}")
                continue

        return {
            "questions": questions,
            "total_questions": len(questions),
            "time_taken": round(time.time() - start_time, 2)
        }

    def predict_shortq(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Generate short answer questions (no distractors)"""
        start_time = time.time()

        text = payload.get("input_text", "")
        max_questions = payload.get("max_questions", DEFAULT_MAX_QUESTIONS)

        if not text:
            return {"questions": [], "error": "input_text required"}

        sentences = self.mcq.tokenize_sentences(text)
        keywords = self.mcq.extract_keywords(text, max_questions * 2)
        keyword_context = self.mcq.get_sentences_for_keyword(keywords, sentences)

        questions = []
        for answer, context in keyword_context.items():
            if len(questions) >= max_questions:
                break

            question_text = self.generate_question(context, answer)
            if question_text:
                questions.append({
                    "id": len(questions) + 1,
                    "question": question_text,
                    "answer": answer,
                    "type": "SHORT_ANSWER"
                })

        return {
            "questions": questions,
            "time_taken": round(time.time() - start_time, 2)
        }
