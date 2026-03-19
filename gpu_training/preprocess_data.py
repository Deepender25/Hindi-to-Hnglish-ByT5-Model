"""
preprocess_data.py
==================
Loads the Hindi-Hinglish CSV dataset, cleans it, splits into train/val/test,
and saves as Hugging Face Dataset objects for training.
"""

import pandas as pd
import os
import re
from datasets import Dataset, DatasetDict


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Load CSV and perform cleaning."""
    print(f"Loading data from: {csv_path}")
    
    # Load CSV - no headers, two columns
    df = pd.read_csv(csv_path, header=None, names=["hindi", "hinglish"],
                     encoding="utf-8", on_bad_lines="skip")
    
    original_len = len(df)
    print(f"  Loaded {original_len} rows")
    
    # Drop rows where either column is NaN or empty
    df = df.dropna(subset=["hindi", "hinglish"])
    df = df[df["hindi"].str.strip() != ""]
    df = df[df["hinglish"].str.strip() != ""]
    
    # Strip whitespace
    df["hindi"] = df["hindi"].str.strip()
    df["hinglish"] = df["hinglish"].str.strip()
    
    # Remove exact duplicates
    df = df.drop_duplicates(subset=["hindi", "hinglish"])
    
    cleaned_len = len(df)
    print(f"  After cleaning: {cleaned_len} rows (removed {original_len - cleaned_len})")
    
    # Reset index
    df = df.reset_index(drop=True)
    
    return df


def add_prefix(text: str) -> str:
    """Add task prefix for ByT5 (helps the model understand the task)."""
    return f"transliterate Hindi to Hinglish: {text}"


def prepare_dataset(df: pd.DataFrame) -> DatasetDict:
    """Split data and create HuggingFace DatasetDict."""
    
    # Add task prefix to inputs
    df["input_text"] = df["hindi"].apply(add_prefix)
    df["target_text"] = df["hinglish"]
    
    # Shuffle the data
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split: 85% train, 10% validation, 5% test
    n = len(df)
    train_end = int(0.85 * n)
    val_end = int(0.95 * n)
    
    train_df = df[:train_end][["input_text", "target_text"]]
    val_df = df[train_end:val_end][["input_text", "target_text"]]
    test_df = df[val_end:][["input_text", "target_text"]]
    
    print(f"\n  Split sizes:")
    print(f"    Train: {len(train_df)}")
    print(f"    Validation: {len(val_df)}")
    print(f"    Test: {len(test_df)}")
    
    # Convert to HuggingFace Datasets
    dataset_dict = DatasetDict({
        "train": Dataset.from_pandas(train_df, preserve_index=False),
        "validation": Dataset.from_pandas(val_df, preserve_index=False),
        "test": Dataset.from_pandas(test_df, preserve_index=False),
    })
    
    return dataset_dict


def main():
    # Input and output paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_csv = os.path.join(script_dir, "..", "hindi_hinglish_dataset_final.csv")  # Point to the dataset
    output_dir = os.path.join(script_dir, "processed_data")
    
    # Load and clean
    df = load_and_clean_data(input_csv)
    
    # Show some examples
    print("\n  Sample data:")
    for i in range(min(5, len(df))):
        print(f"    Hindi:    {df.iloc[i]['hindi']}")
        print(f"    Hinglish: {df.iloc[i]['hinglish']}")
        print()
    
    # Prepare dataset splits
    dataset = prepare_dataset(df)
    
    # Save to disk
    print(f"\n  Saving processed dataset to: {output_dir}")
    dataset.save_to_disk(output_dir)
    print("  Done!")
    
    return dataset


if __name__ == "__main__":
    main()
