"""Fix the Colab notebook Step 3 and Step 6 cells."""
import json, os

NB_PATH = os.path.join(os.path.dirname(__file__), 'Colab_ByT5_Training.ipynb')

with open(NB_PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

# Find the correct cell indices by searching for content
step3_idx = None
step6_idx = None
for i, cell in enumerate(cells):
    src = ''.join(cell.get('source', []))
    if cell['cell_type'] == 'code' and 'pd.read_csv' in src and 'DatasetDict' in src:
        step3_idx = i
    if cell['cell_type'] == 'code' and 'trainer.save_model' in src:
        step6_idx = i

print(f'Step 3 code cell index: {step3_idx}')
print(f'Step 6 code cell index: {step6_idx}')

# ── Rewrite Step 3 ──
if step3_idx is not None:
    cells[step3_idx]['source'] = [
        "import pandas as pd\n",
        "from datasets import Dataset, DatasetDict\n",
        "import re\n",
        "\n",
        "MAX_LENGTH = 1024  # ByT5 max token length (= max bytes)\n",
        "TASK_PREFIX = 'transliterate Hindi to Hinglish: '\n",
        "PREFIX_BYTES = len(TASK_PREFIX.encode('utf-8'))  # ~36 bytes\n",
        "\n",
        "# ── 1. Load raw CSV ──\n",
        "print('Loading dataset...')\n",
        "df = pd.read_csv(\n",
        "    csv_path,\n",
        "    header=None,\n",
        "    names=['hindi', 'hinglish'],\n",
        "    encoding='utf-8',\n",
        "    on_bad_lines='skip',\n",
        "    dtype=str,            # Force string type (no auto-conversion)\n",
        "    keep_default_na=False  # Don't treat 'NA' or empty as NaN\n",
        ")\n",
        "raw_count = len(df)\n",
        "print(f'   Raw rows loaded: {raw_count}')\n",
        "\n",
        "# ── 2. Clean text: strip whitespace, normalize spaces ──\n",
        "df['hindi'] = df['hindi'].str.strip()\n",
        "df['hinglish'] = df['hinglish'].str.strip()\n",
        "df['hindi'] = df['hindi'].str.replace(r'\\s+', ' ', regex=True)\n",
        "df['hinglish'] = df['hinglish'].str.replace(r'\\s+', ' ', regex=True)\n",
        "\n",
        "# ── 3. Remove empty / whitespace-only rows ──\n",
        "df = df[(df['hindi'].str.len() > 0) & (df['hinglish'].str.len() > 0)]\n",
        "after_empty = len(df)\n",
        "\n",
        "# ── 4. Remove exact duplicates ──\n",
        "df = df.drop_duplicates(subset=['hindi', 'hinglish']).reset_index(drop=True)\n",
        "after_dedup = len(df)\n",
        "\n",
        "# ── 5. Byte-length filtering for ByT5 ──\n",
        "# ByT5 tokenizes at byte level: 1 byte = 1 token\n",
        "# Hindi UTF-8: ~3 bytes/char, Hinglish: ~1 byte/char\n",
        "# Input = prefix + hindi text, must fit in MAX_LENGTH bytes\n",
        "# Output = hinglish text, must also fit in MAX_LENGTH bytes\n",
        "df['input_bytes'] = (TASK_PREFIX + df['hindi']).apply(lambda x: len(x.encode('utf-8')))\n",
        "df['output_bytes'] = df['hinglish'].apply(lambda x: len(x.encode('utf-8')))\n",
        "\n",
        "too_long = df[(df['input_bytes'] > MAX_LENGTH) | (df['output_bytes'] > MAX_LENGTH)]\n",
        "df = df[(df['input_bytes'] <= MAX_LENGTH) & (df['output_bytes'] <= MAX_LENGTH)]\n",
        "df = df.reset_index(drop=True)\n",
        "after_length = len(df)\n",
        "\n",
        "# ── 6. Data Quality Report ──\n",
        "print()\n",
        "print('=' * 55)\n",
        "print('  DATA PREPROCESSING REPORT')\n",
        "print('=' * 55)\n",
        "print(f'  Raw rows loaded:         {raw_count:>6}')\n",
        "print(f'  After removing empty:     {after_empty:>6}  (dropped {raw_count - after_empty})')\n",
        "print(f'  After deduplication:      {after_dedup:>6}  (dropped {after_empty - after_dedup})')\n",
        "print(f'  After byte-length filter: {after_length:>6}  (dropped {after_dedup - after_length})')\n",
        "print(f'  -----------------------------------')\n",
        "print(f'  Final dataset size:       {after_length:>6}')\n",
        "print()\n",
        "print(f'  Byte stats (input  = prefix + Hindi):')\n",
        "print(f'     Min: {df[\"input_bytes\"].min():>4}  Max: {df[\"input_bytes\"].max():>4}  Avg: {df[\"input_bytes\"].mean():.0f}')\n",
        "print(f'  Byte stats (output = Hinglish):')\n",
        "print(f'     Min: {df[\"output_bytes\"].min():>4}  Max: {df[\"output_bytes\"].max():>4}  Avg: {df[\"output_bytes\"].mean():.0f}')\n",
        "print('=' * 55)\n",
        "\n",
        "if len(too_long) > 0:\n",
        "    print(f'\\nWARNING: {len(too_long)} rows exceeded {MAX_LENGTH} bytes and were excluded:')\n",
        "    for _, row in too_long.head(3).iterrows():\n",
        "        print(f'   [{row[\"input_bytes\"]}B in / {row[\"output_bytes\"]}B out] {row[\"hindi\"][:60]}...')\n",
        "\n",
        "# ── 7. Add task prefix and build HuggingFace dataset ──\n",
        "df['input_text'] = TASK_PREFIX + df['hindi']\n",
        "df['target_text'] = df['hinglish']\n",
        "\n",
        "# Shuffle and split (85% train, 10% val, 5% test)\n",
        "df = df.sample(frac=1, random_state=42).reset_index(drop=True)\n",
        "n = len(df)\n",
        "train_end = int(0.85 * n)\n",
        "val_end = int(0.95 * n)\n",
        "\n",
        "dataset = DatasetDict({\n",
        "    'train': Dataset.from_pandas(df[:train_end][['input_text', 'target_text']], preserve_index=False),\n",
        "    'validation': Dataset.from_pandas(df[train_end:val_end][['input_text', 'target_text']], preserve_index=False),\n",
        "    'test': Dataset.from_pandas(df[val_end:][['input_text', 'target_text']], preserve_index=False),\n",
        "})\n",
        "\n",
        "print(f'\\nFinal HuggingFace Dataset:')\n",
        "print(dataset)\n",
        "print(f'\\nSample (first row):')\n",
        "print(f'   Input:  {dataset[\"train\"][0][\"input_text\"][:100]}...')\n",
        "print(f'   Target: {dataset[\"train\"][0][\"target_text\"][:100]}...')\n",
    ]
    print(f'  -> Step 3 cell [{step3_idx}] updated!')
else:
    print('  ERROR: Could not find Step 3 code cell!')

# ── Rewrite Step 6 ──
if step6_idx is not None:
    cells[step6_idx]['source'] = [
        "import shutil\n",
        "\n",
        "# Save to Colab's fast local disk first (avoids Drive I/O errors)\n",
        "LOCAL_SAVE = '/content/hindi_hinglish_model_trained'\n",
        "trainer.save_model(LOCAL_SAVE)\n",
        "tokenizer.save_pretrained(LOCAL_SAVE)\n",
        "print('Saved locally!')\n",
        "\n",
        "# Copy to Google Drive (more reliable than direct save)\n",
        "DRIVE_SAVE = os.path.join(PROJECT_DIR, 'hindi_hinglish_model_trained')\n",
        "if os.path.exists(DRIVE_SAVE):\n",
        "    shutil.rmtree(DRIVE_SAVE)\n",
        "shutil.copytree(LOCAL_SAVE, DRIVE_SAVE)\n",
        "\n",
        "print(f'\\nModel saved to Google Drive!')\n",
        "print(f'   Path: {DRIVE_SAVE}')\n",
        "print(f'   Files: {os.listdir(DRIVE_SAVE)}')\n",
    ]
    print(f'  -> Step 6 cell [{step6_idx}] updated!')
else:
    print('  ERROR: Could not find Step 6 code cell!')

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)

print('Done! Notebook saved.')
