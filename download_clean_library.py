import sys
import os
import re
import html
import struct
import urllib.request

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

out_dir = "C:/Users/PC MOD/PolarisThink/clean_books"
os.makedirs(out_dir, exist_ok=True)

books_to_download = [
    # Dostoevsky
    ("http://az.lib.ru/d/dostoewskij_f_m/text_0060.shtml", "dostoevsky_crime_and_punishment.txt", "Преступление и наказание"),
    ("http://az.lib.ru/d/dostoewskij_f_m/text_0080.shtml", "dostoevsky_demons.txt", "Бесы"),
    ("http://az.lib.ru/d/dostoewskij_f_m/text_0050.shtml", "dostoevsky_gambler.txt", "Игрок"),
    # Bulgakov
    ("http://az.lib.ru/b/bulgakow_m_a/text_1924_rokovye_yaitza.shtml", "bulgakov_fatal_eggs.txt", "Роковые яйца"),
    ("http://az.lib.ru/b/bulgakow_m_a/text_1924_diavoliada.shtml", "bulgakov_diaboliad.txt", "Дьяволиада"),
    ("http://az.lib.ru/b/bulgakow_m_a/text_1924_belaya_gvardia.shtml", "bulgakov_white_guard.txt", "Белая гвардия"),
    # Gogol
    ("http://az.lib.ru/g/gogolx_n_w/text_0040.shtml", "gogol_viy.txt", "Вий"),
    ("http://az.lib.ru/g/gogolx_n_w/text_0050.shtml", "gogol_the_nose.txt", "Нос"),
    ("http://az.lib.ru/g/gogolx_n_w/text_0090.shtml", "gogol_the_overcoat.txt", "Шинель"),
    ("http://az.lib.ru/g/gogolx_n_w/text_0010.shtml", "gogol_dikanka.txt", "Вечера на хуторе"),
]

print("--- 1. Downloading Pure Classic Literature from az.lib.ru ---")
total_downloaded_bytes = 0
for url, fname, title in books_to_download:
    fpath = os.path.join(out_dir, fname)
    if os.path.exists(fpath) and os.path.getsize(fpath) > 10000:
        print(f"Already present: {title:30} ({os.path.getsize(fpath):,} bytes)")
        continue

    print(f"Fetching {title} ({url})...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw_html = resp.read().decode('cp1251', errors='ignore')

        # Strip headers and footers from Lib.ru
        # Usually between </small> or </h1> and </pre> or </body>
        text = re.sub(r'<script.*?</script>', '', raw_html, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'<style.*?</style>', '', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'<[^>]+>', ' ', text)
        text = html.unescape(text)

        # Remove extra whitespace
        lines = [line.strip() for line in text.splitlines()]
        clean_text = "\n".join([line for line in lines if line])

        with open(fpath, "w", encoding="utf-8") as f_out:
            f_out.write(clean_text)

        size = os.path.getsize(fpath)
        total_downloaded_bytes += size
        print(f"  -> Saved {title}: {size:,} bytes")
    except Exception as e:
        print(f"  -> Failed to download {title}: {e}")

# 2. Add Stephen King novel
king_path = "C:/Users/PC MOD/Downloads/King_Stiven_Ono.txt"
print("--- 2. Checking Stephen King's 'It' ---")
with open(king_path, "r", encoding="utf-8", errors="replace") as f:
    king_text = f.read()
print(f"Loaded 'It': {len(king_text):,} characters")

# 3. Add Causal Stories (ROCStories)
stories_path = "C:/Users/PC MOD/PolarisThink/books/rustories.train.final2.json"
print("--- 3. Checking Causal Stories ---")
import json
with open(stories_path, "r", encoding="utf-8") as f:
    stories_data = json.load(f)

story_paragraphs = []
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
        story_paragraphs.append(full)
print(f"Loaded {len(story_paragraphs):,} clean causal stories")

# 4. Assemble High-Purity Literature Corpus
print("--- 4. Assembling High-Purity Literature Corpus ---")
final_corpus_path = "C:/Users/PC MOD/PolarisThink/clean_books/corpus_pure_literature.txt"
with open(final_corpus_path, "w", encoding="utf-8") as out:
    # 1. Stephen King 'It'
    out.write(king_text)
    out.write("\n\n")

    # 2. All classic literature books
    for _, fname, title in books_to_download:
        fpath = os.path.join(out_dir, fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f_in:
                out.write(f"\n\n=== {title} ===\n\n")
                out.write(f_in.read())
                out.write("\n\n")

    # 3. Causal Logic Stories
    out.write("\n\n=== ИСТОРИИ И ПРИЧИННО-СЛЕДСТВЕННЫЕ СВЯЗИ ===\n\n")
    for st in story_paragraphs:
        out.write(st + "\n\n")

    # 4. Stephen King 'It' once more for horror weighting
    out.write("\n\n=== СТИВЕН КИНГ: ОНО ===\n\n")
    out.write(king_text)

corpus_size = os.path.getsize(final_corpus_path)
print(f"Pure Literature Corpus created: {corpus_size:,} bytes ({corpus_size/(1024*1024):.2f} MB)")

# 5. Tokenize into binary tokens with 2048-BPE
print("--- 5. Tokenizing into Binary Dataset (2048-BPE) ---")
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file("C:/Users/PC MOD/PolarisThink/bpe_tokenizer_2048.json")

with open(final_corpus_path, "r", encoding="utf-8") as f:
    full_text = f.read()

encoded = tokenizer.encode(full_text)
print(f"Total tokens in Pure Literature Corpus: {len(encoded.ids):,}")

bin_path = "C:/Users/PC MOD/PolarisThink/data_pure_literature_2048.bin"
token_bytes = bytearray()
for tid in encoded.ids:
    token_bytes.extend(struct.pack("<I", tid))

with open(bin_path, "wb") as f:
    f.write(token_bytes)

print(f"Saved {len(token_bytes):,} bytes ({len(token_bytes)/(1024*1024):.2f} MB) to {bin_path}")
