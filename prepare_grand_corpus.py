import sys
import os
import json
import struct
import urllib.request

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

os.makedirs("C:/Users/PC MOD/PolarisThink/books", exist_ok=True)

# 1. Download inkoziev/ru_stories
stories_path = "C:/Users/PC MOD/PolarisThink/books/rustories.train.final2.json"
if not os.path.exists(stories_path):
    print("--- 1. Downloading inkoziev/ru_stories (36.8 MB) ---")
    url = "https://huggingface.co/datasets/inkoziev/ru_stories/resolve/main/rustories.train.final2.json"
    urllib.request.urlretrieve(url, stories_path)
    print("Downloaded stories:", os.path.getsize(stories_path), "bytes")
else:
    print("--- 1. inkoziev/ru_stories already downloaded ---")

# 2. Extract stories
print("--- 2. Processing Causal Stories ---")
with open(stories_path, "r", encoding="utf-8") as f:
    stories_data = json.load(f)

story_texts = []
for s in stories_data:
    sentences = [
        s.get("sentence1", "").strip(),
        s.get("sentence2", "").strip(),
        s.get("sentence3", "").strip(),
        s.get("sentence4", "").strip(),
        s.get("sentence5", "").strip(),
    ]
    full = " ".join([st for st in sentences if st])
    if full:
        story_texts.append(full)

print(f"Loaded {len(story_texts):,} causal stories.")

# 3. Read dialogues
dialogues_path = "C:/Users/PC MOD/PolarisThink/books/russian_dialogues_25mb.txt"
print("--- 3. Reading Dialogues ---")
with open(dialogues_path, "r", encoding="utf-8") as f:
    dialogues_text = f.read()

# 4. Read Stephen King novel
king_path = "C:/Users/PC MOD/Downloads/King_Stiven_Ono.txt"
print("--- 4. Reading Stephen King novel ---")
with open(king_path, "r", encoding="utf-8", errors="replace") as f:
    king_text = f.read()

# 5. Build balanced combined corpus
print("--- 5. Building Balanced Grand Corpus ---")
combined_corpus_path = "C:/Users/PC MOD/PolarisThink/books/corpus_grand.txt"
with open(combined_corpus_path, "w", encoding="utf-8") as out:
    # First: Stephen King novel
    out.write(king_text)
    out.write("\n\n")
    # Second: Causal Stories (separated by paragraphs)
    for st in story_texts:
        out.write(st + "\n\n")
    # Third: Clean Dialogue pairs
    out.write(dialogues_text)
    out.write("\n\n")
    # Repeat King novel to weight horror style
    out.write(king_text)

total_chars = os.path.getsize(combined_corpus_path)
print(f"Combined corpus saved to {combined_corpus_path} ({total_chars / (1024*1024):.2f} MB)")

# 6. Encode with 2048-BPE
print("--- 6. Tokenizing Combined Corpus with 2048-BPE ---")
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file("C:/Users/PC MOD/PolarisThink/bpe_tokenizer_2048.json")

with open(combined_corpus_path, "r", encoding="utf-8") as f:
    corpus_all = f.read()

encoded = tokenizer.encode(corpus_all)
total_tokens = len(encoded.ids)
print(f"Total tokens in Grand Corpus: {total_tokens:,}")

# Write raw u32 little endian binary dataset
bin_path = "C:/Users/PC MOD/PolarisThink/data_grand_2048.bin"
token_bytes = bytearray()
for tid in encoded.ids:
    token_bytes.extend(struct.pack("<I", tid))

with open(bin_path, "wb") as f:
    f.write(token_bytes)

print(f"Saved {len(token_bytes):,} bytes ({len(token_bytes)/(1024*1024):.2f} MB) to {bin_path}")
