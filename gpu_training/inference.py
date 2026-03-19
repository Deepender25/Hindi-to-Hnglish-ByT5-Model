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

MAX_INPUT_LENGTH = 1024
MAX_OUTPUT_LENGTH = 1024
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
        "मैंने अपने फोन पर फिटनेस ट्रैकर ऐप का उपयोग करके रोजाना वॉक ट्रैक की",
        "महामारी विज्ञान के मॉडल और डेटा विज़ुअलाइज़ेशन ने सार्वजनिक स्वास्थ्य संकटों के दौरान नीति निर्माताओं को सूचित निर्णय लेने में सहायता की है",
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
