"""
Translate RACE dataset from English to Vietnamese
Using VinAI's translation model

RACE dataset: https://huggingface.co/datasets/ehovy/race
- article: passage
- question: question text
- options: 4 choices
- answer: A/B/C/D
"""

# Disable TensorFlow import in transformers
import os
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class RaceTranslator:
    def __init__(self, device: str = None):
        """Initialize translation model"""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"Device: {self.device}")

        print("Loading VinAI En->Vi translation model...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            "vinai/vinai-translate-en2vi-v2",
            src_lang="en_XX"
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained("vinai/vinai-translate-en2vi-v2")
        self.model.to(self.device)
        self.model.eval()
        print("Translation model ready!")

    def translate(self, texts: list, batch_size: int = 8) -> list:
        """Translate list of texts from English to Vietnamese"""
        if isinstance(texts, str):
            texts = [texts]

        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            input_ids = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    **input_ids,
                    decoder_start_token_id=self.tokenizer.lang_code_to_id["vi_VN"],
                    num_return_sequences=1,
                    num_beams=5,
                    early_stopping=True,
                    max_length=512
                )

            translated = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
            results.extend(translated)

        return results

    def translate_race_sample(self, sample: dict) -> dict:
        """Translate a single RACE sample"""
        # Collect all texts to translate in one batch
        texts_to_translate = [
            sample['article'],
            sample['question'],
        ] + list(sample['options'])

        # Translate all at once
        translated = self.translate(texts_to_translate)

        # Map answer letter to index
        answer_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
        correct_idx = answer_map.get(sample['answer'], 0)

        return {
            'article': translated[0],
            'question': translated[1],
            'options': translated[2:6],
            'answer': sample['answer'],
            'correct_index': correct_idx,
            'correct_option': translated[2 + correct_idx],
            # Keep original for reference
            'original': {
                'article': sample['article'],
                'question': sample['question'],
                'options': sample['options'],
                'answer': sample['answer']
            }
        }


def test_translation(n_samples: int = 10):
    """Test translation with n samples"""
    print(f"\n{'='*60}")
    print(f"Testing translation with {n_samples} samples")
    print('='*60)

    # Load RACE dataset
    print("\nLoading RACE dataset...")
    dataset = load_dataset("ehovy/race", "all")
    print(f"Train: {len(dataset['train'])} samples")
    print(f"Validation: {len(dataset['validation'])} samples")
    print(f"Test: {len(dataset['test'])} samples")

    # Initialize translator
    translator = RaceTranslator()

    # Translate samples
    print(f"\nTranslating {n_samples} samples from validation set...")
    results = []

    for i in tqdm(range(n_samples)):
        sample = dataset['validation'][i]
        translated = translator.translate_race_sample(sample)
        results.append(translated)

        # Print sample
        print(f"\n{'='*60}")
        print(f"Sample {i+1}")
        print('='*60)

        print(f"\n📖 ARTICLE (first 300 chars):")
        print(f"EN: {sample['article'][:300]}...")
        print(f"VI: {translated['article'][:300]}...")

        print(f"\n❓ QUESTION:")
        print(f"EN: {sample['question']}")
        print(f"VI: {translated['question']}")

        print(f"\n📝 OPTIONS:")
        for j, (en_opt, vi_opt) in enumerate(zip(sample['options'], translated['options'])):
            marker = "✅" if j == translated['correct_index'] else "  "
            print(f"{marker} {chr(65+j)}. EN: {en_opt}")
            print(f"      VI: {vi_opt}")

        print(f"\n✓ Correct Answer: {sample['answer']}")

    # Save results
    output_file = "race_translated_test.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Saved {len(results)} samples to {output_file}")

    return results


def translate_full_dataset(split: str = "train", output_file: str = None, batch_size: int = 8):
    """Translate full dataset split"""
    print(f"\n{'='*60}")
    print(f"Translating full RACE {split} set")
    print('='*60)

    # Load dataset
    dataset = load_dataset("ehovy/race", "all")
    data = dataset[split]
    print(f"Total samples: {len(data)}")

    # Initialize translator
    translator = RaceTranslator()

    # Output file
    output_file = output_file or f"race_{split}_vi.json"

    # Translate all
    results = []
    for i in tqdm(range(len(data)), desc=f"Translating {split}"):
        try:
            sample = data[i]
            translated = translator.translate_race_sample(sample)
            results.append(translated)

            # Save checkpoint every 100 samples
            if (i + 1) % 100 == 0:
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                print(f"\n  Checkpoint: {len(results)} samples saved")

        except Exception as e:
            print(f"\n  Error at sample {i}: {e}")
            continue

    # Final save
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Done! Saved {len(results)} samples to {output_file}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Translate RACE dataset to Vietnamese")
    parser.add_argument("--test", type=int, default=10, help="Test with N samples")
    parser.add_argument("--full", action="store_true", help="Translate full dataset")
    parser.add_argument("--split", type=str, default="train", help="Dataset split (train/validation/test)")
    parser.add_argument("--output", type=str, help="Output file path")

    args = parser.parse_args()

    if args.full:
        translate_full_dataset(split=args.split, output_file=args.output)
    else:
        test_translation(n_samples=args.test)
