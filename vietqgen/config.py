"""
Configuration cho Vietnamese Question Generator
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
STOPWORDS_FILE = os.path.join(DATA_DIR, "stop_words.txt")

# Model configs - ViT5 fine-tuned
# Fine-tuned model path (local)
FINETUNED_MODEL_PATH = os.path.join(BASE_DIR, "vit5-qg-output")
# Fallback to HuggingFace model if local not found
QUESTION_GEN_MODEL = FINETUNED_MODEL_PATH if os.path.exists(FINETUNED_MODEL_PATH) else "namngo/pipeline-vit5-viquad-qg"
PHOBERT_MODEL = "vinai/phobert-base"

WORD2VEC_PATH = os.path.join(os.path.dirname(BASE_DIR), "data", "baomoi.model.bin")


def load_stopwords(filepath: str = None) -> set:
    """Load Vietnamese stopwords từ file"""
    filepath = filepath or STOPWORDS_FILE
    stopwords = set()

    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word:
                    stopwords.add(word.lower())
        print(f"Loaded {len(stopwords)} stopwords from {filepath}")
    else:
        print(f"Warning: Stopwords file not found: {filepath}")
        # Fallback to basic stopwords
        stopwords = {
            "và", "của", "là", "có", "được", "cho", "trong", "để", "với", "này",
            "đã", "các", "những", "một", "về", "từ", "theo", "trên", "tại", "khi",
            "như", "hay", "hoặc", "nhưng", "nếu", "vì", "do", "bởi", "đến", "ra"
        }

    return stopwords


# Load stopwords khi import
VIETNAMESE_STOPWORDS = load_stopwords()

# Sentence length filter
MIN_SENTENCE_LENGTH = 15  # Ký tự tối thiểu cho 1 câu

# MCQ options
DEFAULT_MAX_QUESTIONS = 5
DEFAULT_NUM_DISTRACTORS = 3
