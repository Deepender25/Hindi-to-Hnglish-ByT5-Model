import pandas as pd
import os
import math

# Get the path to the mega dataset (it's in the parent directory)
script_dir = os.path.dirname(os.path.abspath(__file__))
input_file = os.path.join(script_dir, "..", "mega_training_dataset.csv")

# Create a folder to store the 25 splits
output_folder = os.path.join(script_dir, "mega_splits")
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

print(f"Loading {input_file}...")

# Load the dataset (assuming no headers, similar to your first dataset)
# If it has headers, change header=None to header=0
df = pd.read_csv(input_file, encoding='utf-8', header=None)
total_rows = len(df)
print(f"Total rows found: {total_rows}")

# Calculate how many splits we need if we want max ~1000 per split
rows_per_split = 1000
num_splits = math.ceil(total_rows / rows_per_split)

print(f"Splitting into {num_splits} parts of up to {rows_per_split} rows each...")

for i in range(num_splits):
    start_idx = i * rows_per_split
    end_idx = min((i + 1) * rows_per_split, total_rows)
    
    # Slice the dataframe
    split_df = df.iloc[start_idx:end_idx]
    
    # Pad the sequence number with a zero (e.g., 01, 02)
    part_num = f"{i+1:02d}"
    
    # Save to the splits folder
    output_filename = os.path.join(output_folder, f"mega_part_{part_num}.csv")
    split_df.to_csv(output_filename, index=False, header=False, encoding='utf-8')
    
    print(f"Saved {output_filename} ({len(split_df)} rows)")

print("\nDone! All files ready in gpu_training/mega_splits/")
