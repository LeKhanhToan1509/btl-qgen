"""
Answer Extraction using ViT5-QA or Pattern-based
Trích xuất câu trả lời từ văn bản sử dụng model QA hoặc patterns
"""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


@dataclass
class AnswerSpan:
    text: str
    context: str
    question_type: str
    score: float = 1.0


class ViT5AnswerExtractor:
    """Extract answers using QA model or improved patterns"""

    # Template questions for different answer types
    TEMPLATE_QUESTIONS = {
        "PERSON": ["Ai là người được nhắc đến?", "Người nào được đề cập?"],
        "LOCATION": ["Ở đâu?", "Địa điểm nào được nhắc đến?", "Tại đâu?"],
        "TIME": ["Khi nào?", "Vào thời gian nào?", "Năm nào?"],
        "NUMBER": ["Bao nhiêu?", "Số lượng là bao nhiêu?"],
        "ORGANIZATION": ["Tổ chức nào?", "Công ty nào?", "Trường nào?"],
        "WHAT": ["Là gì?", "Cái gì?", "Điều gì?"],
    }

    def __init__(self, model_name: str = None, device: str = None):
        """
        Args:
            model_name: HuggingFace model for Vietnamese QA (optional)
            device: 'cuda' or 'cpu'
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.qa_pipeline = None

        # Try to load QA pipeline if model specified
        if model_name:
            try:
                print(f"Loading QA model: {model_name}")
                self.qa_pipeline = pipeline(
                    "question-answering",
                    model=model_name,
                    tokenizer=model_name,
                    device=0 if self.device == "cuda" else -1
                )
                print("QA model loaded!")
            except Exception as e:
                print(f"Could not load QA model: {e}")
                print("Using pattern-based extraction only")
        else:
            print("Using pattern-based answer extraction")

    def extract_answer(self, context: str, question: str) -> Optional[str]:
        """
        Extract answer from context given a question

        Args:
            context: The text to extract answer from
            question: The question to answer

        Returns:
            Extracted answer text or None
        """
        if not self.qa_pipeline:
            return None

        try:
            result = self.qa_pipeline(question=question, context=context)
            if result and result.get("score", 0) > 0.1:
                return result["answer"].strip()
        except Exception:
            pass

        return None

    def extract_answers_from_text(
        self,
        text: str,
        sentences: List[str],
        max_answers: int = 10
    ) -> List[AnswerSpan]:
        """
        Extract multiple answers from text using template questions

        Args:
            text: Full text
            sentences: List of sentences from text
            max_answers: Maximum number of answers to extract

        Returns:
            List of AnswerSpan objects
        """
        answers = []
        seen_answers = set()

        for sentence in sentences:
            if len(answers) >= max_answers:
                break

            # Try each question type
            for q_type, questions in self.TEMPLATE_QUESTIONS.items():
                if len(answers) >= max_answers:
                    break

                # Use first template question
                question = questions[0]

                try:
                    answer = self.extract_answer(sentence, question)

                    # Validate answer
                    if self._is_valid_answer(answer, sentence, seen_answers):
                        seen_answers.add(answer.lower())
                        answers.append(AnswerSpan(
                            text=answer,
                            context=sentence,
                            question_type=q_type
                        ))
                except Exception as e:
                    continue

        return answers

    def _is_valid_answer(self, answer: str, context: str, seen: set) -> bool:
        """Check if answer is valid"""
        if not answer or len(answer) < 2:
            return False

        # Skip if already seen
        if answer.lower() in seen:
            return False

        # Skip generic/empty answers
        invalid_answers = [
            "không có", "không rõ", "không xác định",
            "không biết", "n/a", "none", ""
        ]
        if answer.lower().strip() in invalid_answers:
            return False

        # Answer should be in context (or close to it)
        # For generative models, answer might be paraphrased
        answer_words = set(answer.lower().split())
        context_words = set(context.lower().split())
        overlap = len(answer_words & context_words) / max(len(answer_words), 1)

        if overlap < 0.3:
            return False

        return True

    def extract_with_patterns(self, text: str, sentences: List[str], max_answers: int = 10) -> List[AnswerSpan]:
        """
        Hybrid extraction: patterns + NER-like heuristics
        Captures numbers, named entities, technical terms, key concepts
        """
        answers = []
        seen = set()

        # Import NER for fallback
        try:
            from underthesea import ner, pos_tag
            HAS_NER = True
        except ImportError:
            HAS_NER = False

        for sentence in sentences:
            if len(answers) >= max_answers:
                break

            # Pattern 1: Numbers with units (QUAN TRỌNG - bắt cả số + đơn vị)
            num_patterns = [
                # "hơn 45.000 sinh viên", "khoảng 2.000 giảng viên"
                (r'((?:hơn|khoảng|gần|trên|dưới)?\s*\d+(?:\.\d{3})*(?:,\d+)?)\s*(người|sinh viên|giảng viên|học sinh|nhân viên|thành viên|cán bộ)', "NUMBER"),
                # "26 hecta", "100 km"
                (r'(\d+(?:\.\d{3})*(?:,\d+)?)\s*(hecta|ha|km|km²|m²|m|tỷ|triệu|nghìn|%|USD|VND|đồng)', "NUMBER"),
                # "năm 1956", "từ năm 2000"
                (r'(?:năm|từ năm|đến năm|vào năm)\s+(\d{4})', "TIME"),
                # "1990-2000"
                (r'(\d{4})\s*[-–]\s*(\d{4})', "TIME"),
                # Standalone year when in context like "thành lập năm 1956"
                (r'(?:thành lập|ra đời|được xây dựng|hoàn thành).*?(\d{4})', "TIME"),
            ]

            for pattern, q_type in num_patterns:
                matches = re.findall(pattern, sentence, re.IGNORECASE)
                for match in matches:
                    if isinstance(match, tuple):
                        answer_text = ' '.join(m.strip() for m in match if m.strip())
                    else:
                        answer_text = match.strip()

                    answer_text = answer_text.strip()
                    if answer_text.lower() not in seen and len(answer_text) > 1:
                        seen.add(answer_text.lower())
                        answers.append(AnswerSpan(
                            text=answer_text,
                            context=sentence,
                            question_type=q_type
                        ))

            # Pattern 2: Titles + Names (GS.TS Nguyễn Văn A)
            title_pattern = r'((?:GS\.?TS\.?|PGS\.?TS\.?|TS\.?|ThS\.?|GS\.?|PGS\.?|Ông|Bà|Ngài)\s+[A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ][a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]*(?:\s+[A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ][a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]*)+)'
            title_matches = re.findall(title_pattern, sentence)
            for match in title_matches:
                if match.lower() not in seen:
                    seen.add(match.lower())
                    answers.append(AnswerSpan(
                        text=match.strip(),
                        context=sentence,
                        question_type="PERSON"
                    ))

            # Pattern 3: Organization names
            org_patterns = [
                r'((?:Trường\s+)?(?:Đại học|Cao đẳng|Học viện|Viện)\s+[A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ][^\.,;]+?)(?=\s+(?:được|là|có|nằm|tại|ở|\,|\.))',
                r'(Công ty\s+[^\.,;]+?)(?=\s+(?:được|là|có|\,|\.))',
            ]
            for pattern in org_patterns:
                org_matches = re.findall(pattern, sentence)
                for match in org_matches:
                    clean = match.strip()
                    if clean.lower() not in seen and len(clean) > 5:
                        seen.add(clean.lower())
                        answers.append(AnswerSpan(
                            text=clean,
                            context=sentence,
                            question_type="ORGANIZATION"
                        ))

            # Pattern 4: Location names
            loc_patterns = [
                r'(?:tại|ở|thuộc|nằm (?:tại|ở))\s+([^\.,;]+?)(?=\s+(?:với|có|\,|\.))',
                r'((?:thành phố|tỉnh|quận|huyện|phường|xã)\s+[A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ][^\.,;]*)',
            ]
            for pattern in loc_patterns:
                loc_matches = re.findall(pattern, sentence, re.IGNORECASE)
                for match in loc_matches:
                    clean = match.strip()
                    if clean.lower() not in seen and len(clean) > 3:
                        seen.add(clean.lower())
                        answers.append(AnswerSpan(
                            text=clean,
                            context=sentence,
                            question_type="LOCATION"
                        ))

            # Pattern 5: Technical terms / Key concepts (trong ngoặc kép hoặc ngoặc đơn)
            term_patterns = [
                r'"([^"]+)"',  # "SQL"
                r"'([^']+)'",  # 'index'
                r'\(([A-Z]{2,})\)',  # (DBA), (SQL)
            ]
            for pattern in term_patterns:
                term_matches = re.findall(pattern, sentence)
                for match in term_matches:
                    clean = match.strip()
                    if clean.lower() not in seen and 2 <= len(clean) <= 50:
                        seen.add(clean.lower())
                        answers.append(AnswerSpan(
                            text=clean,
                            context=sentence,
                            question_type="CONCEPT"
                        ))

        # FALLBACK: Nếu không đủ answers, dùng NER + POS để lấy noun phrases
        if len(answers) < max_answers and HAS_NER:
            answers = self._extract_with_ner(sentences, answers, seen, max_answers)

        return answers[:max_answers]

    def _extract_with_ner(self, sentences: List[str], answers: List[AnswerSpan],
                          seen: set, max_answers: int) -> List[AnswerSpan]:
        """Fallback: Extract using NER and POS tagging for any topic"""
        from underthesea import ner, pos_tag

        STOPWORDS = {
            'và', 'của', 'là', 'có', 'được', 'cho', 'trong', 'để', 'với', 'này',
            'đã', 'các', 'những', 'một', 'về', 'từ', 'theo', 'trên', 'tại', 'khi',
            'như', 'hay', 'hoặc', 'nhưng', 'nếu', 'vì', 'do', 'bởi', 'đến', 'ra',
            'thì', 'mà', 'cũng', 'còn', 'đó', 'nó', 'họ', 'chúng', 'ta', 'tôi',
            'bạn', 'anh', 'chị', 'em', 'ông', 'bà', 'người', 'việc', 'điều', 'cái',
            'sự', 'rằng', 'đây', 'kia', 'ấy', 'nào', 'gì', 'sao', 'thế', 'vậy',
            'rất', 'quá', 'lắm', 'hơn', 'nhất', 'chỉ', 'mới', 'đang', 'sẽ', 'phải'
        }

        for sentence in sentences:
            if len(answers) >= max_answers:
                break

            # 1. NER - Named entities
            try:
                entities = ner(sentence)
                current_entity = []
                current_label = None

                for item in entities:
                    if isinstance(item, tuple) and len(item) >= 2:
                        word, label = item[0], item[-1]

                        if label.startswith('B-'):
                            if current_entity:
                                entity_text = ' '.join(current_entity)
                                if entity_text.lower() not in seen and len(entity_text) > 2:
                                    seen.add(entity_text.lower())
                                    answers.append(AnswerSpan(
                                        text=entity_text,
                                        context=sentence,
                                        question_type=current_label or "ENTITY"
                                    ))
                            current_entity = [word]
                            current_label = label[2:]
                        elif label.startswith('I-') and current_label:
                            current_entity.append(word)
                        else:
                            if current_entity:
                                entity_text = ' '.join(current_entity)
                                if entity_text.lower() not in seen and len(entity_text) > 2:
                                    seen.add(entity_text.lower())
                                    answers.append(AnswerSpan(
                                        text=entity_text,
                                        context=sentence,
                                        question_type=current_label or "ENTITY"
                                    ))
                            current_entity = []
                            current_label = None

                if current_entity:
                    entity_text = ' '.join(current_entity)
                    if entity_text.lower() not in seen and len(entity_text) > 2:
                        seen.add(entity_text.lower())
                        answers.append(AnswerSpan(
                            text=entity_text,
                            context=sentence,
                            question_type=current_label or "ENTITY"
                        ))
            except:
                pass

            # 2. POS tagging - Noun phrases (cho mọi chủ đề)
            if len(answers) < max_answers:
                try:
                    tagged = pos_tag(sentence)
                    current_np = []

                    for word, tag in tagged:
                        # N: noun, Np: proper noun, Nc: classifier noun
                        if tag.startswith('N') and word.lower() not in STOPWORDS:
                            current_np.append(word)
                        else:
                            if len(current_np) >= 1:
                                phrase = ' '.join(current_np)
                                # Chỉ lấy cụm danh từ có nghĩa (2+ từ hoặc từ dài)
                                if phrase.lower() not in seen and (len(current_np) >= 2 or len(phrase) > 5):
                                    seen.add(phrase.lower())
                                    answers.append(AnswerSpan(
                                        text=phrase,
                                        context=sentence,
                                        question_type="CONCEPT"
                                    ))
                            current_np = []

                    # Handle remaining
                    if current_np:
                        phrase = ' '.join(current_np)
                        if phrase.lower() not in seen and (len(current_np) >= 2 or len(phrase) > 5):
                            seen.add(phrase.lower())
                            answers.append(AnswerSpan(
                                text=phrase,
                                context=sentence,
                                question_type="CONCEPT"
                            ))
                except:
                    pass

        return answers
