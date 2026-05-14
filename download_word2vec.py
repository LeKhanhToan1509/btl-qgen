"""
Download Vietnamese Word2Vec model (PhoW2V - VinAI)

Chay: python download_word2vec.py

Models:
1. PhoW2V_words_300dims (~1.5GB) - RECOMMENDED - Best quality
2. PhoW2V_words_100dims (~500MB) - Faster, smaller

Source: https://github.com/VinAIResearch/PhoBERT
"""

import os
import urllib.request
import zipfile

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# PhoW2V models (VinAI) - RECOMMENDED
PHOW2V_MODELS = {
    "words_300": {
        "url": "https://public.vinai.io/word2vec_vi_words_300dims.zip",
        "output": os.path.join(DATA_DIR, "PhoW2V_words_300dims"),
        "file": "word2vec_vi_words_300dims.txt",
        "description": "Word-level 300dims (~1.5GB) - Best quality"
    },
    "words_100": {
        "url": "https://public.vinai.io/word2vec_vi_words_100dims.zip",
        "output": os.path.join(DATA_DIR, "PhoW2V_words_100dims"),
        "file": "word2vec_vi_words_100dims.txt",
        "description": "Word-level 100dims (~500MB) - Faster"
    }
}


def download_progress(count, block_size, total_size):
    """Progress bar for download"""
    percent = int(count * block_size * 100 / total_size)
    bar = "=" * (percent // 2) + ">" + " " * (50 - percent // 2)
    print(f"\r[{bar}] {percent}%", end="", flush=True)
    

def download_and_extract(model_key: str):
    """Download and extract PhoW2V model"""
    model_info = PHOW2V_MODELS[model_key]
    url = model_info["url"]
    output_dir = model_info["output"]
    zip_path = output_dir + ".zip"

    print(f"\nDownloading: {model_info['description']}")
    print(f"URL: {url}")
    print(f"Output: {output_dir}")

    try:
        # Download
        print("\nDownloading... (may take several minutes)")
        urllib.request.urlretrieve(url, zip_path, reporthook=download_progress)
        print("\n\nDownload complete!")

        # Extract
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        print("Extraction complete!")

        # Cleanup
        os.remove(zip_path)
        print(f"Cleaned up: {zip_path}")

        return True
    except Exception as e:
        print(f"\nError: {e}")
        return False


def get_model_path(model_key: str) -> str:
    """Get path to model file"""
    model_info = PHOW2V_MODELS[model_key]
    # Check if extracted folder exists
    if os.path.exists(model_info["output"]):
        model_file = os.path.join(model_info["output"], model_info["file"])
        if os.path.exists(model_file):
            return model_file
    return None


def test_word2vec(model_path: str):
    """Test Word2Vec model"""
    from gensim.models import KeyedVectors

    print(f"\nLoading model: {model_path}")
    print("(May take 1-2 minutes...)")

    # PhoW2V uses text format (not binary)
    model = KeyedVectors.load_word2vec_format(model_path, binary=False)

    print(f"Vocabulary size: {len(model.key_to_index):,} words")

    # Test words - PhoW2V uses underscore for compound words
    test_words = [
        "hoc_may",           # hoc may (machine learning)
        "tri_tue_nhan_tao",  # tri tue nhan tao (AI)
        "viet_nam",          # Viet Nam
        "ha_noi",            # Ha Noi
        "may_tinh",          # may tinh (computer)
        "sinh_vien",         # sinh vien (student)
        "bac_si",            # bac si (doctor)
    ]

    print("\n" + "-" * 50)
    print("Testing word similarity:")
    print("-" * 50)

    for word in test_words:
        try:
            similar = model.most_similar(word, topn=5)
            print(f"\n'{word}' similar to:")
            for w, score in similar:
                print(f"  - {w}: {score:.3f}")
        except KeyError:
            print(f"\n'{word}' not in vocabulary")

    return model


if __name__ == "__main__":
    print("=" * 60)
    print("Vietnamese Word2Vec Downloader (PhoW2V - VinAI)")
    print("=" * 60)

    print("\nSelect model to download:")
    print("-" * 40)
    print("1. PhoW2V_words_300dims (~1.5GB) - RECOMMENDED")
    print("2. PhoW2V_words_100dims (~500MB) - Faster")
    print("3. Test existing model")
    print("4. Exit")

    choice = input("\nChoice (1/2/3/4): ").strip()

    if choice == "1":
        model_path = get_model_path("words_300")
        if model_path:
            print(f"Model already exists: {model_path}")
        else:
            download_and_extract("words_300")
            model_path = get_model_path("words_300")

        if model_path:
            test_word2vec(model_path)

    elif choice == "2":
        model_path = get_model_path("words_100")
        if model_path:
            print(f"Model already exists: {model_path}")
        else:
            download_and_extract("words_100")
            model_path = get_model_path("words_100")

        if model_path:
            test_word2vec(model_path)

    elif choice == "3":
        # Find existing model
        model_path = get_model_path("words_300") or get_model_path("words_100")
        if model_path:
            test_word2vec(model_path)
        else:
            print("No model found. Please download first (option 1 or 2).")

    else:
        print("Exiting...")

    print("\n" + "=" * 60)
    print("Usage in VietQGen:")
    print("=" * 60)
    print("""
from vietqgen import VietQGen

# With PhoW2V (recommended)
generator = VietQGen(
    word2vec_path="data/PhoW2V_words_300dims/word2vec_vi_words_300dims.txt"
)

# Generate MCQ with better distractors
result = generator.predict_mcq({
    "input_text": "Hoc may la mot nhanh cua tri tue nhan tao...",
    "max_questions": 5
})

for q in result["questions"]:
    print(q["question"])
    print(q["options"])  # Better distractors!
""")
