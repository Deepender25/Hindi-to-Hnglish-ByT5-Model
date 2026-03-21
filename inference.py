"""
inference.py
============
Load the fine-tuned Hindi→Hinglish ByT5 model and transliterate text.

Usage:
    Interactive mode:  python inference.py
    Single sentence:   python inference.py --text "नमस्ते, कैसे हो?"
    Test mode:         python inference.py --test
"""

import os
import sys
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ─── Configuration ───────────────────────────────────────────────────────────

MAX_INPUT_LENGTH = 256
MAX_OUTPUT_LENGTH = 256
TASK_PREFIX = "transliterate Hindi to Hinglish: "


# ─── Model Loading ───────────────────────────────────────────────────────────

def load_model(model_dir: str):
    """Load the fine-tuned model and tokenizer."""
    print(f"Loading model from: {model_dir}")
    
    if not os.path.exists(model_dir):
        print(f"ERROR: Model not found at {model_dir}")
        print("Please run train_model.py first to train the model!")
        sys.exit(1)
    
    # In transformers v5.2+, there's a bug with saving/loading ByT5 special tokens locally.
    # Therefore, we always load the original tokenizer from HF hub which bypasses the bug,
    # and the fine-tuned weights from our local directory.
    print("Loading original ByT5 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("google/byt5-small")
    
    print("Loading fine-tuned model weights...")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    model.eval()  # set to evaluation mode
    
    print("Model loaded successfully!\n")
    return model, tokenizer


# ─── Transliteration ─────────────────────────────────────────────────────────

def transliterate(text: str, model, tokenizer) -> str:
    """
    Transliterate a single Hindi sentence to Hinglish.
    
    Args:
        text: Hindi text in Devanagari script
        model: Fine-tuned ByT5 model
        tokenizer: ByT5 tokenizer
    
    Returns:
        Hinglish transliteration in Roman script
    """
    # Add task prefix
    input_text = f"{TASK_PREFIX}{text}"
    
    # Tokenize
    inputs = tokenizer(
        input_text,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        return_tensors="pt",
    )
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=MAX_OUTPUT_LENGTH,
            num_beams=5,             # beam search for better quality
            early_stopping=True,
            no_repeat_ngram_size=0,  # transliteration may repeat n-grams naturally
            length_penalty=1.0,
        )
    
    # Decode
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return result


def transliterate_paragraph(text: str, model, tokenizer) -> str:
    """
    Transliterate a paragraph by splitting into sentences, transliterating each,
    then joining back together.
    
    Args:
        text: Hindi paragraph (may contain multiple sentences)
        model: Fine-tuned ByT5 model
        tokenizer: ByT5 tokenizer
    
    Returns:
        Hinglish transliteration of the full paragraph
    """
    # Split by common sentence delimiters while preserving them
    import re
    
    # Split on sentence boundaries but keep the delimiters
    parts = re.split(r'([।\.\!\?\n])', text)
    
    result_parts = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        
        # If it's just a delimiter, keep it
        if part in ['।', '.', '!', '?', '\n']:
            # Replace Hindi purna viram with period
            if part == '।':
                result_parts.append('.')
            else:
                result_parts.append(part)
        else:
            # Transliterate the text part
            transliterated = transliterate(part, model, tokenizer)
            result_parts.append(transliterated)
    
    return ' '.join(result_parts).replace(' .', '.').replace(' !', '!').replace(' ?', '?')


# ─── Test Mode ───────────────────────────────────────────────────────────────

def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]

def character_error_rate(predicted, expected):
    dist = levenshtein_distance(predicted.lower(), expected.lower())
    return dist / max(len(expected), 1)

def word_accuracy(predicted, expected):
    expected_words = set(expected.lower().split())
    predicted_words = set(predicted.lower().split())
    if not expected_words:
        return 1.0
    return len(expected_words & predicted_words) / len(expected_words)

def run_test_csv(model, tokenizer, csv_path):
    """Run transliteration on a CSV file and report accuracy."""
    import pandas as pd
    
    print(f"Loading test data from {csv_path}")
    test_df = pd.read_csv(csv_path, header=None, names=['hindi', 'hinglish'], encoding='utf-8', engine='python', on_bad_lines='skip', dtype=str)
    test_df = test_df.dropna()
    test_cases = list(zip(test_df['hindi'], test_df['hinglish']))
    
    print('=' * 70)
    print(f'  🔥 TESTING ON {len(test_cases)} PAIRS FROM CSV')
    print('=' * 70)
    
    total_exact = 0
    total_cer = 0
    total_word_acc = 0
    total_count = 0
    
    for i, (hindi, expected) in enumerate(test_cases):
        predicted = transliterate(hindi, model, tokenizer)
        exact = 1 if predicted.strip().lower() == expected.strip().lower() else 0
        cer = character_error_rate(predicted, expected)
        wacc = word_accuracy(predicted, expected)
        
        total_exact += exact
        total_cer += cer
        total_word_acc += wacc
        total_count += 1
        
        # Print progress every 50 pairs
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(test_cases)} pairs...")
            
    print('=' * 70)
    print('  📊 MODEL ACCURACY REPORT (CSV DATA)')
    print('=' * 70)
    print(f'Total Pairs Tested: {total_count}')
    if total_count > 0:
        print(f'Exact Match:        {total_exact/total_count*100:.1f}%')
        print(f'Average CER:        {total_cer/total_count*100:.1f}% (lower is better)')
        print(f'Word Accuracy:      {total_word_acc/total_count*100:.1f}% (higher is better)')
    print('=' * 70)


def run_tests(model, tokenizer):
    """Run transliteration on known test cases."""
    test_cases = [
        "नमस्ते, कैसे हो?",
        "मैं बहुत खुश हूँ!",
        "आज बहुत गर्मी है।",
        "तुम कहाँ जा रहे हो?",
        "खाना खा लिया?",
        "मैं ठीक हूँ, शुक्रिया।",
        "फोन चार्जर कहाँ है?",
        "बहुत बढ़िया काम किया!",
        "कल मिलते हैं।",
        "वाईफाई पासवर्ड क्या है?",
        "आप कहाँ जा रहे हो?",
        "अंतर्राष्ट्रीय अंतरिक्ष स्टेशन पर खगोलविदों द्वारा की गई खोजों ने मानवता के ब्रह्मांडीय अस्तित्व के संबंध में हमारी समझ को पूरी तरह से बदल दिया है और नए सिरे से सोचने पर मजबूर कर दिया है",
    ]
    
    print("=" * 70)
    print("  Test Results: Hindi → Hinglish Transliteration")
    print("=" * 70)
    
    for i, hindi in enumerate(test_cases, 1):
        hinglish = transliterate(hindi, model, tokenizer)
        print(f"\n  Test {i}:")
        print(f"    Hindi:    {hindi}")
        print(f"    Hinglish: {hinglish}")
    
    print("\n" + "=" * 70)


# ─── Interactive Mode ────────────────────────────────────────────────────────

def interactive_mode(model, tokenizer):
    """Run interactive transliteration REPL."""
    print("=" * 60)
    print("  Hindi → Hinglish Transliterator")
    print("  Type Hindi text and press Enter to transliterate.")
    print("  Type 'quit' or 'exit' to stop.")
    print("  For paragraphs, use 'para:' prefix.")
    print("=" * 60)
    
    while True:
        try:
            print()
            text = input("  Hindi > ").strip()
            
            if not text:
                continue
            
            if text.lower() in ("quit", "exit", "q"):
                print("  Goodbye!")
                break
            
            # Check if paragraph mode
            if text.lower().startswith("para:"):
                text = text[5:].strip()
                result = transliterate_paragraph(text, model, tokenizer)
            else:
                result = transliterate(text, model, tokenizer)
            
            print(f"  Hinglish > {result}")
            
        except KeyboardInterrupt:
            print("\n  Goodbye!")
            break
        except Exception as e:
            print(f"  Error: {e}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Hindi → Hinglish Transliterator")
    parser.add_argument("--text", type=str, help="Hindi text to transliterate")
    parser.add_argument("--paragraph", type=str, help="Hindi paragraph to transliterate")
    parser.add_argument("--test", action="store_true", help="Run test cases")
    parser.add_argument("--test-csv", type=str, help="Path to CSV file with Hindi,Hinglish pairs to evaluate")
    parser.add_argument("--model-dir", type=str, default=None,
                        help="Path to model directory (default: ./hindi_hinglish_model)")
    args = parser.parse_args()
    
    # Determine model directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = args.model_dir or os.path.join(script_dir, "hindi_hinglish_model")
    
    # Load model
    model, tokenizer = load_model(model_dir)
    
    if args.test:
        run_tests(model, tokenizer)
    elif args.test_csv:
        run_test_csv(model, tokenizer, args.test_csv)
    elif args.text:
        result = transliterate(args.text, model, tokenizer)
        print(f"Hinglish: {result}")
    elif args.paragraph:
        result = transliterate_paragraph(args.paragraph, model, tokenizer)
        print(f"Hinglish: {result}")
    else:
        interactive_mode(model, tokenizer)


if __name__ == "__main__":
    main()
