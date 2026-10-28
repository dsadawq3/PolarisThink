import sys
import json
import struct

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

print("--- 1. Training High-Efficiency BPE (vocab_size=2048) ---")
book_path = "C:/Users/PC MOD/Downloads/King_Stiven_Ono.txt"

tokenizer = Tokenizer(BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=2048,
    special_tokens=["<unk>", "<bos>", "<eos>", "<pad>"],
    initial_alphabet=ByteLevel.alphabet()
)
tokenizer.train([book_path], trainer)

# Save intermediate
tokenizer.save("C:/Users/PC MOD/PolarisThink/bpe_tokenizer_2048.json")

with open("C:/Users/PC MOD/PolarisThink/bpe_tokenizer_2048.json", encoding="utf-8") as f:
    d = json.load(f)

vocab = d['model']['vocab']
merges = d['model']['merges']

# ByteLevel alphabet mapping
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
    byte_to_id[b] = vocab[byte_encoder[b]]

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

# Calculate exact byte sequences for all 2048 tokens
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

print(f"--- 2. Exported bpe_assets_2048.json with {len(merge_list)} merges (vocab_size=2048) ---")

print("--- 3. Pre-encoding entire novel into binary tokens ---")
with open(book_path, encoding="utf-8", errors="replace") as f:
    full_text = f.read()

encoded = tokenizer.encode(full_text)
print(f"Total novel tokens (vocab=2048): {len(encoded.ids):,}")

# Write raw u32 little endian array
token_bytes = bytearray()
for tid in encoded.ids:
    token_bytes.extend(struct.pack("<I", tid))

with open("C:/Users/PC MOD/PolarisThink/data_bpe_2048.bin", "wb") as f:
    f.write(token_bytes)

print(f"Saved {len(token_bytes):,} bytes to C:/Users/PC MOD/PolarisThink/data_bpe_2048.bin")
