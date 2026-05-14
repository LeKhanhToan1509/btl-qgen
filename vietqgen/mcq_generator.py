"""
MCQ Generator using ViT5
Sinh câu hỏi + 4 lựa chọn trực tiếp từ context
"""

import re
import random
from typing import List, Dict, Optional
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


@dataclass
class MCQResult:
    question: str
    options: List[str]
    correct_index: int
    context: str


class ViT5MCQGenerator:
    """Generate complete MCQ using ViT5"""

    def __init__(self, model_name: str = "VietAI/vit5-base", device: str = None):
        """
        Args:
            model_name: ViT5 model (base hoặc large)
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        print(f"Loading ViT5 for MCQ generation: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        print("ViT5 MCQ Generator ready!")

    def generate(self, text: str, temperature: float = 0.7, max_length: int = 256) -> str:
        """Generate text from prompt"""
        encoding = self.tokenizer(
            text,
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
                max_length=max_length,
                num_beams=4,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                early_stopping=True,
                no_repeat_ngram_size=2
            )

        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return result.strip()

    def generate_mcq_from_context(self, context: str, answer: str = None) -> Optional[MCQResult]:
        """
        Generate complete MCQ from context

        Args:
            context: Đoạn văn bản nguồn
            answer: Đáp án (optional, nếu không có sẽ tự sinh)

        Returns:
            MCQResult với question, 4 options, correct_index
        """
        # Prompt để sinh MCQ hoàn chỉnh
        if answer:
            prompt = f"""Tạo câu hỏi trắc nghiệm từ đoạn văn sau. Đáp án đúng là: {answer}

Đoạn văn: {context}

Yêu cầu:
- 1 câu hỏi rõ ràng
- 4 lựa chọn A, B, C, D
- Đánh dấu đáp án đúng bằng *
- Các lựa chọn sai phải hợp lý, liên quan đến ngữ cảnh

Câu hỏi:"""
        else:
            prompt = f"""Tạo câu hỏi trắc nghiệm từ đoạn văn sau:

Đoạn văn: {context}

Yêu cầu:
- 1 câu hỏi rõ ràng về nội dung chính
- 4 lựa chọn A, B, C, D
- Đánh dấu đáp án đúng bằng *
- Các lựa chọn sai phải hợp lý, liên quan đến ngữ cảnh

Câu hỏi:"""

        # Generate
        output = self.generate(prompt, temperature=0.7)

        # Parse output
        return self._parse_mcq_output(output, context)

    def generate_distractors(self, context: str, question: str, answer: str, num: int = 3) -> List[str]:
        """
        Generate distractors for a given question and answer

        Args:
            context: Ngữ cảnh
            question: Câu hỏi
            answer: Đáp án đúng
            num: Số lượng distractors

        Returns:
            List các đáp án sai
        """
        prompt = f"""Dựa vào ngữ cảnh và câu hỏi sau, tạo {num} đáp án sai (distractors) hợp lý.

Ngữ cảnh: {context}

Câu hỏi: {question}
Đáp án đúng: {answer}

Yêu cầu:
- Các đáp án sai phải liên quan đến ngữ cảnh
- Phải khác với đáp án đúng
- Phải có vẻ hợp lý để gây nhiễu

{num} đáp án sai:
1."""

        output = self.generate(prompt, temperature=0.8)

        # Parse distractors
        distractors = self._parse_distractors(output, answer)

        return distractors[:num]

    def _parse_mcq_output(self, output: str, context: str) -> Optional[MCQResult]:
        """Parse MCQ output from model"""
        try:
            lines = output.strip().split('\n')
            question = ""
            options = []
            correct_index = 0

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Check for question (first non-option line)
                if not question and not re.match(r'^[A-D][\.\)]', line):
                    question = line

                # Check for options
                opt_match = re.match(r'^([A-D])[\.\)]\s*\*?\s*(.+)', line)
                if opt_match:
                    letter, text = opt_match.groups()
                    # Check if this is correct answer (marked with *)
                    if '*' in line:
                        correct_index = len(options)
                    options.append(text.strip().replace('*', '').strip())

            if question and len(options) >= 2:
                # Pad options if needed
                while len(options) < 4:
                    options.append(f"Lựa chọn {len(options) + 1}")

                return MCQResult(
                    question=question,
                    options=options[:4],
                    correct_index=correct_index,
                    context=context
                )

        except Exception as e:
            print(f"Parse error: {e}")

        return None

    def _parse_distractors(self, output: str, answer: str) -> List[str]:
        """Parse distractors from model output"""
        distractors = []
        answer_lower = answer.lower()

        # Try to find numbered items
        lines = output.strip().split('\n')
        for line in lines:
            line = line.strip()
            # Remove numbering (1., 2., -, •, etc.)
            clean = re.sub(r'^[\d\.\-\•\*]+\s*', '', line).strip()

            if clean and clean.lower() != answer_lower and len(clean) > 1:
                distractors.append(clean)

        # If no numbered items found, split by common delimiters
        if not distractors:
            parts = re.split(r'[,;]|\d+[\.\)]', output)
            for part in parts:
                clean = part.strip()
                if clean and clean.lower() != answer_lower and len(clean) > 2:
                    distractors.append(clean)

        return distractors


class HybridMCQGenerator:
    """
    Hybrid approach: ViT5 QG + ViT5 Distractor Generation
    Kết hợp model QG hiện tại với ViT5 sinh distractors
    """

    def __init__(self, qg_model_path: str, device: str = None):
        """
        Args:
            qg_model_path: Path to fine-tuned QG model
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Load QG model (existing fine-tuned)
        print(f"Loading QG model: {qg_model_path}")
        self.qg_tokenizer = AutoTokenizer.from_pretrained(qg_model_path)
        self.qg_model = AutoModelForSeq2SeqLM.from_pretrained(qg_model_path)
        self.qg_model.to(self.device)
        self.qg_model.eval()

        # Load base ViT5 for distractor generation
        print("Loading ViT5 for distractor generation...")
        self.dist_tokenizer = AutoTokenizer.from_pretrained("VietAI/vit5-base")
        self.dist_model = AutoModelForSeq2SeqLM.from_pretrained("VietAI/vit5-base")
        self.dist_model.to(self.device)
        self.dist_model.eval()

        print("Hybrid MCQ Generator ready!")

    def generate_question(self, context: str, answer: str) -> str:
        """Generate question using fine-tuned QG model"""
        input_text = f"generate question: {context} answer: {answer}"

        encoding = self.qg_tokenizer(
            input_text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = self.qg_model.generate(
                input_ids=encoding["input_ids"].to(self.device),
                attention_mask=encoding["attention_mask"].to(self.device),
                max_length=128,
                num_beams=4,
                early_stopping=True
            )

        return self.qg_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    def generate_distractors(self, context: str, question: str, answer: str, num: int = 3) -> List[str]:
        """Generate distractors using ViT5 base"""
        prompt = f"""Ngữ cảnh: {context}

Câu hỏi: {question}
Đáp án đúng: {answer}

Tạo {num} đáp án sai hợp lý, liên quan đến ngữ cảnh:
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
                max_length=128,
                num_beams=4,
                do_sample=True,
                temperature=0.8,
                top_p=0.9
            )

        output = self.dist_tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Parse
        distractors = []
        answer_lower = answer.lower()

        for line in output.split('\n'):
            clean = re.sub(r'^[\d\.\-\•\*]+\s*', '', line.strip()).strip()
            if clean and clean.lower() != answer_lower and len(clean) > 1:
                distractors.append(clean)

        # Fallback: split by comma
        if not distractors:
            for part in output.split(','):
                clean = part.strip()
                if clean and clean.lower() != answer_lower:
                    distractors.append(clean)

        return distractors[:num]

    def generate_mcq(self, context: str, answer: str) -> Optional[MCQResult]:
        """Generate complete MCQ"""
        question = self.generate_question(context, answer)
        if not question or len(question) < 5:
            return None

        distractors = self.generate_distractors(context, question, answer)

        # Build options
        options = [answer] + distractors
        while len(options) < 4:
            options.append(f"Lựa chọn {len(options) + 1}")

        # Shuffle
        indices = list(range(len(options)))
        random.shuffle(indices)
        shuffled_options = [options[i] for i in indices]
        correct_index = indices.index(0)

        return MCQResult(
            question=question,
            options=shuffled_options,
            correct_index=correct_index,
            context=context
        )
