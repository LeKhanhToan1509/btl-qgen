"""
Convert Word2Vec txt to .kv format for faster loading
Run once: python convert_word2vec.py
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from gensim.models import KeyedVectors
import os

# Paths
INPUT_PATH = r"E:\PTIT\40Study\AI\extract_pdf\data\word2vec_vi_words_300dims\word2vec_vi_words_300dims.txt"
OUTPUT_PATH = r"E:\PTIT\40Study\AI\extract_pdf\VietQGen\data\vi_word2vec.kv"

print("Loading Word2Vec (this takes 2-3 minutes)...")
model = KeyedVectors.load_word2vec_format(INPUT_PATH, binary=False)

print(f"Vocabulary: {len(model):,} words")

# Save as .kv format
OUTPUT_PATH = r"E:\PTIT\40Study\AI\extract_pdf\VietQGen\data\vi_word2vec.kv"
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
print(f"Saving to: {OUTPUT_PATH}")
model.save(OUTPUT_PATH)

print("Done! Next time will load much faster.")

# Test
print("\nTesting...")
similar = model.most_similar("hà_nội", topn=5)
print("Words similar to 'hà_nội':")
for word, score in similar:
    print(f"  {word}: {score:.3f}")
