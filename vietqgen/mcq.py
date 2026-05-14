"""
Vietnamese MCQ Module
- Keyword extraction: underthesea NER + POS
- Distractor generation: Word2Vec similarity (2M+ words)
"""

import os
import re
from typing import List, Dict, Optional
from collections import OrderedDict

from underthesea import sent_tokenize, word_tokenize, pos_tag, ner

try:
    from gensim.models import KeyedVectors
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False

try:
    import fasttext
    import fasttext.util
    HAS_FASTTEXT = True
except ImportError:
    HAS_FASTTEXT = False

from .config import VIETNAMESE_STOPWORDS, MIN_SENTENCE_LENGTH, DATA_DIR


class VietnameseMCQ:
    """Vietnamese MCQ: keyword extraction + distractor generation"""

    def __init__(self, word2vec_path: str = None, auto_download: bool = True):
        """
        Args:
            word2vec_path: Path to Word2Vec model (.txt or .bin)
            auto_download: Auto download FastText if no model found
        """
        self.stopwords = VIETNAMESE_STOPWORDS
        self.word2vec = None
        self.fasttext_model = None

        # Try Word2Vec first
        if word2vec_path:
            self._load_word2vec(word2vec_path)
        else:
            # Search paths (including parent directories)
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            parent_data = os.path.join(os.path.dirname(base_dir), "data")

            default_paths = [
                # .kv files first (fast load)
                os.path.join(DATA_DIR, "vi_word2vec.kv"),
                os.path.join(parent_data, "vi_word2vec.kv"),
                # .txt files as fallback (slow load)
                os.path.join(parent_data, "word2vec_vi_words_300dims", "word2vec_vi_words_300dims.txt"),
                os.path.join(DATA_DIR, "word2vec_vi_words_300dims", "word2vec_vi_words_300dims.txt"),
            ]
            for path in default_paths:
                if os.path.exists(path):
                    self._load_word2vec(path)
                    break

        # Fallback to FastText auto-download
        if not self.word2vec and auto_download and HAS_FASTTEXT:
            self._load_fasttext()

        if self.word2vec:
            print(f"Word2Vec loaded: {len(self.word2vec):,} words")
        elif self.fasttext_model:
            print("FastText loaded (Vietnamese)")
        else:
            print("Warning: No word embedding. Distractors will be generic.")

    def _load_word2vec(self, path: str):
        """Load Word2Vec model (.kv, .txt, or .bin)"""
        if not HAS_GENSIM:
            print("Warning: gensim not installed. pip install gensim")
            return

        if not os.path.exists(path):
            return

        try:
            print(f"Loading Word2Vec: {path}")

            if path.endswith('.kv'):
                # Gensim KeyedVectors format (fast load)
                self.word2vec = KeyedVectors.load(path)
            else:
                # Word2Vec text/binary format
                is_binary = path.endswith('.bin')
                self.word2vec = KeyedVectors.load_word2vec_format(path, binary=is_binary)

        except Exception as e:
            print(f"Error loading Word2Vec: {e}")

    def _load_fasttext(self):
        """Auto-download and load FastText Vietnamese"""
        if not HAS_FASTTEXT:
            return

        try:
            print("Downloading FastText Vietnamese (first time only, ~1.2GB)...")
            fasttext.util.download_model('vi', if_exists='ignore')
            self.fasttext_model = fasttext.load_model('cc.vi.300.bin')
            print("FastText loaded!")
        except Exception as e:
            print(f"FastText download failed: {e}")

    # =========================================================================
    # LAYER 1: Sentence Tokenization
    # =========================================================================

    def tokenize_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        sentences = sent_tokenize(text)
        return [s.strip() for s in sentences if len(s.strip()) > MIN_SENTENCE_LENGTH]

    # =========================================================================
    # LAYER 2: Keyword/Answer Extraction
    # =========================================================================

    def extract_keywords(self, text: str, max_keywords: int = 5) -> List[str]:
        """
        Extract keywords as potential answers
        Uses: NER + POS tagging + Regex patterns
        """
        keywords = []

        # 1. Named Entity Recognition
        try:
            entities = ner(text)
            current_entity = []
            current_label = None

            for item in entities:
                if isinstance(item, tuple) and len(item) >= 2:
                    word, label = item[0], item[-1]

                    # Build multi-word entities
                    if label.startswith('B-'):
                        if current_entity:
                            keywords.append(' '.join(current_entity))
                        current_entity = [word]
                        current_label = label[2:]
                    elif label.startswith('I-') and current_label:
                        current_entity.append(word)
                    else:
                        if current_entity:
                            keywords.append(' '.join(current_entity))
                        current_entity = []
                        current_label = None

            if current_entity:
                keywords.append(' '.join(current_entity))
        except:
            pass

        # 2. POS tagging - extract noun phrases
        try:
            tagged = pos_tag(text)
            current_np = []

            for word, tag in tagged:
                if tag.startswith('N') and word.lower() not in self.stopwords:
                    current_np.append(word)
                else:
                    if len(current_np) >= 1:
                        phrase = ' '.join(current_np)
                        if len(phrase) > 2:
                            keywords.append(phrase)
                    current_np = []

            if current_np:
                keywords.append(' '.join(current_np))
        except:
            pass

        # 3. Regex patterns
        # Years
        years = re.findall(r'\b\d{4}\b', text)
        keywords.extend(years)

        # Numbers with units
        numbers = re.findall(r'\d+(?:\.\d{3})*(?:,\d+)?\s*(?:triệu|tỷ|km|m|USD|VND|%|người|năm)', text)
        keywords.extend(numbers)

        # Deduplicate and filter
        seen = set()
        unique = []
        for kw in keywords:
            kw = kw.strip()
            kw_lower = kw.lower()
            if kw_lower not in seen and len(kw) > 1 and kw_lower not in self.stopwords:
                seen.add(kw_lower)
                unique.append(kw)

        return unique[:max_keywords]

    def get_sentences_for_keyword(self, keywords: List[str], sentences: List[str]) -> Dict[str, str]:
        """Map each keyword to its containing sentence(s)"""
        result = {}

        for kw in keywords:
            kw_lower = kw.lower()
            for sent in sentences:
                if kw_lower in sent.lower():
                    if kw not in result:
                        result[kw] = sent
                    else:
                        # Append more context
                        result[kw] = result[kw] + ' ' + sent
                    break

        return result

    # =========================================================================
    # LAYER 4: Distractor Generation (Word2Vec)
    # =========================================================================

    def _normalize_for_word2vec(self, text: str) -> str:
        """
        Normalize text for Word2Vec lookup
        PhoW2V uses underscore + lowercase: "Hà Nội" -> "hà_nội"
        """
        # Lowercase and replace spaces with underscore
        normalized = text.lower().strip()
        normalized = normalized.replace(' ', '_')
        return normalized

    def _denormalize_from_word2vec(self, text: str) -> str:
        """Convert back: "học_máy" -> "học máy" """
        return text.replace('_', ' ')

    def _is_valid_distractor(self, word: str) -> bool:
        """Filter out noise: emails, URLs, garbage text"""
        word_lower = word.lower()

        # Skip emails
        if '@' in word or '.com' in word_lower or '.vn' in word_lower:
            return False

        # Skip URLs
        if 'http' in word_lower or 'www' in word_lower:
            return False

        # Skip if contains too many special chars
        special_count = sum(1 for c in word if c in '[](){}|\\/<>*#$%^&+=~`')
        if special_count > 0:
            return False

        # Skip if too many consecutive consonants (not Vietnamese)
        if re.search(r'[bcdfghjklmnpqrstvwxz]{4,}', word_lower):
            return False

        # Skip pure numbers or codes
        if re.match(r'^[\d\W]+$', word):
            return False

        return True

    def get_distractors(self, answer: str, num_distractors: int = 3) -> List[str]:
        """
        Generate distractors using Word2Vec/FastText similarity

        Args:
            answer: The correct answer
            num_distractors: Number of wrong options to generate

        Returns:
            List of distractors (similar but wrong answers)
        """
        distractors = []

        # Strategy 0: Check if answer contains number -> use numeric distractors FIRST
        if self._has_number_pattern(answer):
            distractors = self._get_distractors_numeric(answer, num_distractors)
            if len(distractors) >= num_distractors:
                return distractors[:num_distractors]

        # Strategy 1: Word2Vec (for non-numeric answers)
        if self.word2vec and len(distractors) < num_distractors:
            needed = num_distractors - len(distractors)
            w2v_distractors = self._get_distractors_word2vec(answer, needed)
            distractors.extend(w2v_distractors)

        # Strategy 2: FastText
        if len(distractors) < num_distractors and self.fasttext_model:
            needed = num_distractors - len(distractors)
            ft_distractors = self._get_distractors_fasttext(answer, needed)
            distractors.extend(ft_distractors)

        # Strategy 3: Fallback - domain database / generic
        if len(distractors) < num_distractors:
            needed = num_distractors - len(distractors)
            fallback = self._get_distractors_fallback(answer, needed)
            distractors.extend(fallback)

        return distractors[:num_distractors]

    def _has_number_pattern(self, text: str) -> bool:
        """Check if text contains a number pattern"""
        return bool(re.search(r'\d+(?:\.\d{3})*(?:,\d+)?', text))

    def _get_distractors_numeric(self, answer: str, num: int) -> List[str]:
        """Generate numeric distractors by varying the number in answer"""
        import random
        distractors = []

        # Extract number and unit from answer
        # Pattern: "hơn 45.000 sinh viên" -> number=45000, prefix="hơn ", unit=" sinh viên"
        match = re.match(
            r'^((?:hơn|khoảng|gần|trên|dưới|khoảng hơn)?\s*)(\d+(?:\.\d{3})*(?:,\d+)?)\s*(.*)$',
            answer.strip(),
            re.IGNORECASE
        )

        if not match:
            return []

        prefix, num_str, unit = match.groups()
        prefix = prefix.strip()
        unit = unit.strip()

        # Parse number (Vietnamese format: 45.000 = 45000)
        try:
            # Remove thousand separators (.) and convert decimal (,) to (.)
            clean_num = num_str.replace('.', '').replace(',', '.')
            value = float(clean_num)
        except ValueError:
            return []

        # Generate variations
        if value >= 1000:
            # Large numbers: vary by 10-50%
            multipliers = [0.5, 0.6, 0.7, 0.8, 1.2, 1.3, 1.5, 2.0]
        elif value >= 100:
            # Medium numbers: vary more
            multipliers = [0.3, 0.5, 0.7, 1.3, 1.5, 2.0, 3.0]
        else:
            # Small numbers: add/subtract
            multipliers = [0.5, 0.7, 1.5, 2.0, 3.0]

        random.shuffle(multipliers)

        for mult in multipliers:
            new_val = value * mult
            if new_val == value or new_val <= 0:
                continue

            # Format number back to Vietnamese style
            if new_val >= 1000:
                # Add thousand separators
                formatted = f"{int(new_val):,}".replace(',', '.')
            elif new_val == int(new_val):
                formatted = str(int(new_val))
            else:
                formatted = f"{new_val:.1f}".replace('.', ',')

            # Rebuild answer with new number
            if prefix:
                new_answer = f"{prefix} {formatted} {unit}".strip()
            else:
                new_answer = f"{formatted} {unit}".strip()

            # Clean up extra spaces
            new_answer = ' '.join(new_answer.split())

            if new_answer not in distractors:
                distractors.append(new_answer)

            if len(distractors) >= num:
                break

        return distractors[:num]

    def _get_distractors_word2vec(self, answer: str, num: int) -> List[str]:
        """Get distractors using Word2Vec similarity"""
        if not self.word2vec:
            return []

        distractors = []
        answer_lower = answer.lower()
        answer_normalized = self._normalize_for_word2vec(answer)

        try:
            # Find similar words (get more to filter)
            similar_words = self.word2vec.most_similar(answer_normalized, topn=num * 5)

            for word, score in similar_words:
                # Only filter out very low similarity
                if score < 0.3:
                    continue

                denormalized = self._denormalize_from_word2vec(word)

                # Skip if same as answer
                if denormalized.lower() == answer_lower:
                    continue

                # Skip very short or strange words
                if len(denormalized) < 2:
                    continue

                # Skip noise (emails, URLs, garbage)
                if not self._is_valid_distractor(denormalized):
                    continue

                # Capitalize first letter for proper nouns
                if answer[0].isupper():
                    denormalized = denormalized.title()

                distractors.append(denormalized)

                if len(distractors) >= num:
                    break

        except KeyError:
            # Word not in vocabulary, try without underscore
            pass

        return distractors[:num]

    def _get_distractors_fasttext(self, answer: str, num: int) -> List[str]:
        """Get distractors using FastText"""
        if not self.fasttext_model:
            return []

        distractors = []
        try:
            # FastText get_nearest_neighbors
            neighbors = self.fasttext_model.get_nearest_neighbors(answer.lower(), k=num * 3)

            for score, word in neighbors:
                if word.lower() != answer.lower() and 0.3 < score < 0.85:
                    if self._is_valid_distractor(word):
                        distractors.append(word)
                if len(distractors) >= num:
                    break
        except:
            pass

        return distractors[:num]

    def _get_distractors_fallback(self, answer: str, num: int) -> List[str]:
        """Fallback distractor generation"""
        import random
        distractors = []
        answer_lower = answer.lower().strip()

        # 1. Year pattern
        year_match = re.match(r'^(\d{4})$', answer.strip())
        if year_match:
            year = int(year_match.group(1))
            offsets = [-1, 1, -2, 2, -5, 5, -10, 10]
            random.shuffle(offsets)
            for offset in offsets:
                new_year = year + offset
                if 1800 <= new_year <= 2030:
                    distractors.append(str(new_year))
                if len(distractors) >= num:
                    break
            return distractors[:num]

        # 2. Number with unit
        num_match = re.match(r'^([\d.,]+)\s*(.*)$', answer.strip())
        if num_match:
            num_str, unit = num_match.groups()
            try:
                value = float(num_str.replace('.', '').replace(',', '.'))
                multipliers = [0.5, 0.7, 1.3, 1.5, 2.0, 0.3, 0.8, 1.2]
                random.shuffle(multipliers)
                for mult in multipliers:
                    new_val = value * mult
                    if new_val != value:
                        if new_val == int(new_val):
                            formatted = f"{int(new_val):,}".replace(',', '.')
                        else:
                            formatted = f"{new_val:,.1f}".replace(',', 'X').replace('.', ',').replace('X', '.')
                        distractors.append(f"{formatted} {unit}".strip())
                    if len(distractors) >= num:
                        break
                return distractors[:num]
            except:
                pass

        # 3. Domain database
        domain_db = self._get_domain_database()
        for key, values in domain_db.items():
            if key in answer_lower or answer_lower in key:
                random.shuffle(values)
                return values[:num]

        # 4. Generic
        generic = ["Không xác định", "Chưa có thông tin", "Đang cập nhật"]
        return generic[:num]

    def _get_domain_database(self) -> Dict[str, List[str]]:
        """Expanded domain database for fallback distractors"""
        return {
            # Locations
            "hà nội": ["Hồ Chí Minh", "Đà Nẵng", "Hải Phòng", "Cần Thơ", "Huế"],
            "hồ chí minh": ["Hà Nội", "Đà Nẵng", "Hải Phòng", "Bình Dương", "Đồng Nai"],
            "việt nam": ["Thái Lan", "Campuchia", "Lào", "Singapore", "Malaysia"],
            "đông nam á": ["Đông Á", "Nam Á", "Trung Á", "Tây Á", "Châu Âu"],

            # Organizations
            "openai": ["Google", "Microsoft", "Meta", "Amazon", "Apple"],
            "google": ["Microsoft", "Apple", "Meta", "Amazon", "OpenAI"],
            "microsoft": ["Google", "Apple", "Meta", "Amazon", "IBM"],
            "vinai": ["FPT AI", "Viettel AI", "VNG", "VNPT", "CMC"],

            # Tech products
            "chatgpt": ["Bard", "Claude", "Copilot", "Gemini", "LLaMA"],
            "gpt-4": ["GPT-3", "PaLM", "Claude", "Gemini", "LLaMA"],

            # People
            "hồ chí minh": ["Võ Nguyên Giáp", "Phạm Văn Đồng", "Lê Duẩn", "Trường Chinh"],
            "nguyễn du": ["Nguyễn Trãi", "Hồ Xuân Hương", "Nguyễn Đình Chiểu", "Tố Hữu"],

            # Tech concepts - AI/ML
            "học máy": ["học sâu", "trí tuệ nhân tạo", "khoa học dữ liệu", "thống kê"],
            "học sâu": ["học máy", "mạng neural", "học tăng cường", "học không giám sát"],
            "trí tuệ nhân tạo": ["học máy", "robot", "tự động hóa", "phần mềm"],

            # Database & SQL
            "sql": ["NoSQL", "MySQL", "PostgreSQL", "Oracle", "MongoDB"],
            "mysql": ["PostgreSQL", "Oracle", "SQL Server", "MariaDB", "SQLite"],
            "postgresql": ["MySQL", "Oracle", "SQL Server", "MongoDB", "SQLite"],
            "mongodb": ["PostgreSQL", "MySQL", "Redis", "Cassandra", "CouchDB"],
            "dba": ["Developer", "DevOps", "SysAdmin", "Data Engineer", "Backend Developer"],
            "cơ sở dữ liệu": ["hệ thống file", "bộ nhớ cache", "data warehouse", "data lake"],
            "lập chỉ mục": ["truy vấn", "tối ưu hóa", "partition", "sharding"],
            "truy vấn": ["lập chỉ mục", "stored procedure", "trigger", "view"],
            "index": ["primary key", "foreign key", "constraint", "trigger"],
            "bảng": ["view", "stored procedure", "function", "trigger"],
            "câu lệnh sql": ["stored procedure", "trigger", "function", "view"],
            "lệnh sql": ["stored procedure", "trigger", "function", "script"],

            # Programming
            "python": ["Java", "JavaScript", "C++", "Go", "Rust"],
            "java": ["Python", "C#", "C++", "Kotlin", "Scala"],
            "javascript": ["TypeScript", "Python", "Java", "Go", "Rust"],
            "api": ["SDK", "library", "framework", "module", "plugin"],
            "backend": ["frontend", "fullstack", "devops", "mobile"],
            "frontend": ["backend", "fullstack", "UI/UX", "mobile"],
            "framework": ["library", "SDK", "API", "module", "package"],
            "biến": ["hằng số", "hàm", "lớp", "đối tượng"],
            "hàm": ["biến", "lớp", "phương thức", "module"],
            "lớp": ["đối tượng", "interface", "abstract class", "struct"],
            "vòng lặp": ["điều kiện", "hàm", "đệ quy", "iterator"],

            # IT Roles
            "developer": ["tester", "designer", "devops", "architect", "manager"],
            "lập trình viên": ["kiểm thử viên", "thiết kế viên", "quản trị viên", "kiến trúc sư"],
            "quản trị viên": ["lập trình viên", "kiểm thử viên", "kỹ sư DevOps", "kiến trúc sư"],

            # Networking
            "server": ["client", "database", "cache", "proxy", "gateway"],
            "máy chủ": ["máy khách", "router", "switch", "firewall"],
            "http": ["HTTPS", "FTP", "SSH", "TCP", "UDP"],
            "ip": ["MAC", "DNS", "TCP", "UDP", "URL"],

            # Education
            "đại học": ["cao đẳng", "trung cấp", "phổ thông", "tiểu học"],
            "sinh viên": ["học sinh", "nghiên cứu sinh", "giảng viên", "giáo viên"],

            # General
            "công ty": ["tập đoàn", "tổ chức", "doanh nghiệp", "cơ quan"],
            "thành phố": ["tỉnh", "quận", "huyện", "thị xã"],
        }

    def mcq_available(self, word: str) -> bool:
        """Check if we can generate MCQ for this word"""
        if self.word2vec:
            normalized = self._normalize_for_word2vec(word)
            return normalized in self.word2vec
        return True  # Fallback always available
