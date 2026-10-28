# -*- coding: utf-8 -*-
import os
import sys
import json
import struct
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

corpus_out = "C:/Users/PC MOD/PolarisThink/grand_clean_russian_corpus.txt"
stories_json = "C:/Users/PC MOD/PolarisThink/books/rustories.train.final2.json"
custom_stories = "C:/Users/PC MOD/PolarisThink/dataset_causal_russian_stories.txt"

print("--- 1. Building Grand Clean Russian Corpus ---")
with open(corpus_out, "w", encoding="utf-8") as out_f:
    # 1. Custom synthesized causal stories
    if os.path.exists(custom_stories):
        print("  [+] Merging custom procedural stories...")
        with open(custom_stories, "r", encoding="utf-8") as f:
            out_f.write(f.read())
            out_f.write("\n\n")

    # 2. Russian ROCStories (Causal 5-sentence stories)
    if os.path.exists(stories_json):
        print("  [+] Merging ru_stories (5-act causal stories)...")
        with open(stories_json, "r", encoding="utf-8") as f:
            roc_data = json.load(f)
        for s in roc_data:
            sentences = [
                s.get("sentence1", "").strip(),
                s.get("sentence2", "").strip(),
                s.get("sentence3", "").strip(),
                s.get("sentence4", "").strip(),
                s.get("sentence5", "").strip(),
            ]
            full_story = " ".join([st for st in sentences if st])
            if full_story:
                out_f.write(full_story + "\n\n")

size_mb = os.path.getsize(corpus_out) / (1024 * 1024)
print(f"[✓] Grand corpus ready: {corpus_out} ({size_mb:.2f} MB)")

print("\n--- 2. Training Tailored Causal BPE Tokenizer (vocab_size=2048) ---")
tokenizer = Tokenizer(BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=2048,
    special_tokens=["<unk>", "<bos>", "<eos>", "<pad>"],
    initial_alphabet=ByteLevel.alphabet()
)
tokenizer.train([corpus_out], trainer)
tokenizer.save("C:/Users/PC MOD/PolarisThink/bpe_tokenizer_2048.json")

# Export to PolarisThink bpe_assets_2048.json format
with open("C:/Users/PC MOD/PolarisThink/bpe_tokenizer_2048.json", encoding="utf-8") as f:
    d = json.load(f)

vocab = d['model']['vocab']
merges = d['model']['merges']

byte_encoder = {}
n = 0
for b in range(256):
    if (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255):
        byte_encoder[b] = chr(b)
    else:
        byte_encoder[b] = chr(256 + n)
        n += 1

byte_decoder = {v: k for k, v in byte_encoder.items()}

byte_to_id = [0] * 256
for b in range(256):
    byte_to_id[b] = vocab.get(byte_encoder[b], 0)

merge_list = []
for rank, merge_item in enumerate(merges):
    if isinstance(merge_item, list):
        part_a, part_b = merge_item[0], merge_item[1]
    else:
        parts = merge_item.split(' ')
        part_a, part_b = parts[0], parts[1]
    
    if part_a in vocab and part_b in vocab:
        id_a = vocab[part_a]
        id_b = vocab[part_b]
        merged_str = part_a + part_b
        if merged_str in vocab:
            new_id = vocab[merged_str]
            merge_list.append([id_a, id_b, rank, new_id])

id_to_bytes = []
for token_id in range(2048):
    token_str = None
    for k, v in vocab.items():
        if v == token_id:
            token_str = k
            break
    if token_str is None or token_id in [0, 1, 2, 3]:
        id_to_bytes.append([])
    else:
        raw_b = [byte_decoder[c] for c in token_str if c in byte_decoder]
        id_to_bytes.append(raw_b)

assets = {
    "vocab_size": 2048,
    "bos_token": 1,
    "eos_token": 2,
    "byte_to_id": byte_to_id,
    "merges": merge_list,
    "id_to_bytes": id_to_bytes
}

with open("C:/Users/PC MOD/PolarisThink/bpe_assets_2048.json", "w", encoding="utf-8") as f:
    json.dump(assets, f)

print(f"[✓] Exported bpe_assets_2048.json ({len(merge_list)} merges)")

print("\n--- 3. Pre-tokenizing Grand Corpus into Binary u32 tokens ---")
with open(corpus_out, "r", encoding="utf-8") as f:
    text_data = f.read()

encoded = tokenizer.encode(text_data)
total_tokens = len(encoded.ids)
print(f"[✓] Tokenized successfully! Total tokens: {total_tokens:,}")

bin_out = "C:/Users/PC MOD/PolarisThink/data_causal_stories_2048.bin"
token_bytes = bytearray()
for tid in encoded.ids:
    token_bytes.extend(struct.pack("<I", tid))

with open(bin_out, "wb") as f:
    f.write(token_bytes)

print(f"[✓] Binary dataset saved: {bin_out} ({len(token_bytes)/(1024*1024):.2f} MB)")

# Roundtrip verification test
sample_text = "Мальчик Миша пошел во двор чинить свой велосипед."
enc_sample = tokenizer.encode(sample_text)
dec_sample = tokenizer.decode(enc_sample.ids)
print(f"\n--- 4. Verification Check ---")
print(f"Sample: '{sample_text}'")
print(f"Tokens: {enc_sample.ids} (length: {len(enc_sample.ids)} tokens)")
print(f"Decoded: '{dec_sample}'")
