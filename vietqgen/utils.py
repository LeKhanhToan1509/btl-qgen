"""
Utility functions cho Vietnamese Question Generator
"""

import json
import re
from typing import List, Dict, Any


def clean_text(text: str) -> str:
    """
    Làm sạch văn bản tiếng Việt

    Args:
        text: Văn bản cần làm sạch

    Returns:
        Văn bản đã làm sạch
    """
    # Loại bỏ multiple spaces
    text = re.sub(r'\s+', ' ', text)

    # Loại bỏ multiple newlines
    text = re.sub(r'\n+', '\n', text)

    # Strip
    text = text.strip()

    return text


def load_json(filepath: str) -> Any:
    """Load JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Any, filepath: str):
    """Save data to JSON file"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def format_mcq_for_display(question: Dict) -> str:
    """
    Format câu hỏi MCQ để hiển thị đẹp

    Args:
        question: Dict chứa thông tin câu hỏi

    Returns:
        String formatted
    """
    output = []
    output.append(f"Câu {question.get('id', '?')}. {question.get('question', '')}")
    output.append(f"")

    # Tạo list options bao gồm cả đáp án đúng
    all_options = [question.get('answer', '')] + question.get('options', [])

    # Shuffle để đáp án không luôn ở vị trí A
    import random
    random.shuffle(all_options)

    labels = ['A', 'B', 'C', 'D', 'E', 'F']
    correct_label = None

    for i, opt in enumerate(all_options[:4]):  # Max 4 options
        label = labels[i]
        output.append(f"   {label}. {opt}")
        if opt == question.get('answer'):
            correct_label = label

    output.append(f"")
    output.append(f"Đáp án: {correct_label}")

    return '\n'.join(output)


def export_to_text(questions: List[Dict], filepath: str):
    """
    Export danh sách câu hỏi ra file text

    Args:
        questions: List các câu hỏi
        filepath: Đường dẫn file output
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        for i, q in enumerate(questions, 1):
            q_copy = q.copy()
            q_copy['id'] = i
            f.write(format_mcq_for_display(q_copy))
            f.write('\n\n' + '=' * 50 + '\n\n')


def export_to_json(questions: List[Dict], filepath: str):
    """
    Export danh sách câu hỏi ra file JSON

    Args:
        questions: List các câu hỏi
        filepath: Đường dẫn file output
    """
    save_json(questions, filepath)


class QuestionValidator:
    """Validate chất lượng câu hỏi sinh ra"""

    @staticmethod
    def is_valid_question(question: str) -> bool:
        """
        Kiểm tra câu hỏi có hợp lệ không

        Args:
            question: Câu hỏi cần kiểm tra

        Returns:
            True nếu hợp lệ
        """
        if not question or len(question) < 10:
            return False

        # Phải có dấu chấm hỏi hoặc từ hỏi
        question_words = ['gì', 'nào', 'sao', 'như thế nào', 'bao nhiêu', 'khi nào', 'ở đâu', 'ai', 'tại sao']
        has_question_indicator = '?' in question or any(w in question.lower() for w in question_words)

        return has_question_indicator

    @staticmethod
    def is_valid_mcq(question_obj: Dict) -> bool:
        """
        Kiểm tra câu hỏi MCQ có đầy đủ thông tin không

        Args:
            question_obj: Dict chứa câu hỏi

        Returns:
            True nếu hợp lệ
        """
        required_fields = ['question', 'answer']
        for field in required_fields:
            if not question_obj.get(field):
                return False

        # Check question validity
        if not QuestionValidator.is_valid_question(question_obj['question']):
            return False

        return True
