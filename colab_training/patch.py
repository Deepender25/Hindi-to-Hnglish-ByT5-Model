import json

notebook_path = r"c:\Users\yadav\OneDrive\Desktop\projects\Hindi-to-Hinglish\try again for ml approach\colab_training\Colab_ByT5_Training.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Step 8 markdown cell
for cell in nb['cells']:
    if cell['cell_type'] == 'markdown' and '## Step 8: Hard Test Cases 🔥\n' in ''.join(cell['source']):
        cell['source'] = [
            "## Step 8: Test on Custom CSV 🔥\n",
            "Load pairs from a CSV file in Google Drive to test the model."
        ]
        break

# Step 8 code cell
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and 'hard_test_cases = {' in ''.join(cell['source']):
        cell['source'] = [
            "import pandas as pd\n",
            "\n",
            "# ── UPDATE THIS PATH to where your 800 pairs CSV is ──\n",
            "csv_test_path = '/content/drive/MyDrive/Hindi_Hinglish_ByT5/test_data.csv'  # <-- Change this!\n",
            "\n",
            "print(f'Loading test data from {csv_test_path}')\n",
            "test_df = pd.read_csv(csv_test_path, header=None, names=['hindi', 'hinglish'], encoding='utf-8', engine='python', on_bad_lines='skip', dtype=str)\n",
            "test_df = test_df.dropna()\n",
            "test_cases = list(zip(test_df['hindi'], test_df['hinglish']))\n",
            "\n",
            "print('=' * 70)\n",
            "print(f'  🔥 TESTING ON {len(test_cases)} PAIRS FROM CSV')\n",
            "print('=' * 70)\n",
            "\n",
            "for hindi, expected in test_cases[:20]:  # Only print first 20 for preview\n",
            "    predicted = transliterate(hindi)\n",
            "    match = '✅' if predicted.strip().lower() == expected.strip().lower() else '❌'\n",
            "    print(f'\\n    {match} Hindi:    {hindi}')\n",
            "    print(f'       Expected: {expected}')\n",
            "    print(f'       Got:      {predicted}')\n",
            "\n",
            "if len(test_cases) > 20:\n",
            "    print(f'\\n... and {len(test_cases) - 20} more rows (not printed to save space).')\n",
            "\n",
            "print('\\n' + '=' * 70)\n"
        ]
        break

# Step 9 code cell (accuracy report)
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and 'total_exact = 0\n' in ''.join(cell['source']):
        cell['source'] = [
            "def levenshtein_distance(s1, s2):\n",
            "    \"\"\"Calculate the Levenshtein (edit) distance between two strings.\"\"\"\n",
            "    if len(s1) < len(s2):\n",
            "        return levenshtein_distance(s2, s1)\n",
            "    if len(s2) == 0:\n",
            "        return len(s1)\n",
            "    prev_row = range(len(s2) + 1)\n",
            "    for i, c1 in enumerate(s1):\n",
            "        curr_row = [i + 1]\n",
            "        for j, c2 in enumerate(s2):\n",
            "            insertions = prev_row[j + 1] + 1\n",
            "            deletions = curr_row[j] + 1\n",
            "            substitutions = prev_row[j] + (c1 != c2)\n",
            "            curr_row.append(min(insertions, deletions, substitutions))\n",
            "        prev_row = curr_row\n",
            "    return prev_row[-1]\n",
            "\n",
            "def character_error_rate(predicted, expected):\n",
            "    \"\"\"CER = edit_distance / length_of_expected. Lower is better (0 = perfect).\"\"\"\n",
            "    dist = levenshtein_distance(predicted.lower(), expected.lower())\n",
            "    return dist / max(len(expected), 1)\n",
            "\n",
            "def word_accuracy(predicted, expected):\n",
            "    \"\"\"Percentage of words in expected that appear in predicted.\"\"\"\n",
            "    expected_words = set(expected.lower().split())\n",
            "    predicted_words = set(predicted.lower().split())\n",
            "    if not expected_words:\n",
            "        return 1.0\n",
            "    return len(expected_words & predicted_words) / len(expected_words)\n",
            "\n",
            "# ── Run full evaluation ──\n",
            "total_exact = 0\n",
            "total_cer = 0\n",
            "total_word_acc = 0\n",
            "total_count = 0\n",
            "\n",
            "for hindi, expected in test_cases:\n",
            "    predicted = transliterate(hindi)\n",
            "    exact = 1 if predicted.strip().lower() == expected.strip().lower() else 0\n",
            "    cer = character_error_rate(predicted, expected)\n",
            "    wacc = word_accuracy(predicted, expected)\n",
            "    total_exact += exact\n",
            "    total_cer += cer\n",
            "    total_word_acc += wacc\n",
            "    total_count += 1\n",
            "\n",
            "# ── Print Report ──\n",
            "print('=' * 70)\n",
            "print('  📊 MODEL ACCURACY REPORT (CSV DATA)')\n",
            "print('=' * 70)\n",
            "print(f'Total Pairs Tested: {total_count}')\n",
            "if total_count > 0:\n",
            "    print(f'Exact Match:        {total_exact/total_count*100:.1f}%')\n",
            "    print(f'Average CER:        {total_cer/total_count*100:.1f}% (lower is better)')\n",
            "    print(f'Word Accuracy:      {total_word_acc/total_count*100:.1f}% (higher is better)')\n",
            "print('=' * 70)\n"
        ]
        break

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print("Notebook updated!")
