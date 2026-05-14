"""
Vietnamese Question Generation Pipeline

Usage:
    python pipeline_v3.py --file input.txt --output questions.json
    python pipeline_v3.py --text "Văn bản..."

First time: python download_word2vec.py (download Word2Vec model)
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
import argparse
import random
from typing import List
from dataclasses import dataclass, asdict

from vietqgen import VietQGen


@dataclass
class MCQ:
    id: int
    question: str
    answer: str
    options: List[str]
    correct_index: int

    def to_dict(self):
        return asdict(self)


def generate_mcq(text: str, max_questions: int = 5, num_options: int = 4) -> List[MCQ]:
    """Generate MCQ questions from Vietnamese text"""

    # Initialize generator
    generator = VietQGen()

    # Generate
    result = generator.predict_mcq({
        "input_text": text,
        "max_questions": max_questions
    })

    # Format output
    questions = []
    for q in result.get("questions", []):
        # Build options: answer + distractors
        answer = q["answer"]
        distractors = q.get("options", [])[:num_options - 1]

        # Pad if needed
        while len(distractors) < num_options - 1:
            distractors.append(f"Lựa chọn {len(distractors) + 2}")

        options = [answer] + distractors

        # Shuffle
        indices = list(range(len(options)))
        random.shuffle(indices)
        options = [options[i] for i in indices]
        correct_index = indices.index(0)

        questions.append(MCQ(
            id=q["id"],
            question=q["question"],
            answer=answer,
            options=options,
            correct_index=correct_index
        ))

    return questions


def print_questions(questions: List[MCQ]):
    """Pretty print questions"""
    print("\n" + "=" * 60)
    print(f"GENERATED {len(questions)} QUESTIONS")
    print("=" * 60)

    for q in questions:
        print(f"\nCâu {q.id}: {q.question}")
        for i, opt in enumerate(q.options):
            marker = "*" if i == q.correct_index else " "
            print(f"  {marker} {chr(65+i)}. {opt}")


def main():
    parser = argparse.ArgumentParser(description="Vietnamese MCQ Generator")
    parser.add_argument("--text", type=str, help="Input text")
    parser.add_argument("--file", type=str, help="Input file")
    parser.add_argument("--output", type=str, help="Output JSON")
    parser.add_argument("--max", type=int, default=5, help="Max questions")
    args = parser.parse_args()

    # Get input
    if args.text:
        text = args.text
    elif args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        print("Usage: python pipeline_v3.py --text 'Văn bản...' --output out.json")
        print("       python pipeline_v3.py --file input.txt --output out.json")
        return 1

    # Generate questions
    questions = generate_mcq(text, max_questions=args.max)

    # Print to console
    print_questions(questions)

    # Save to file if specified
    if args.output:
        output_data = [q.to_dict() for q in questions]
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"\nSaved to {args.output}")

    return 0


if __name__ == "__main__":
    main()