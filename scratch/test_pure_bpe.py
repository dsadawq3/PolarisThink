import json
from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import ByteLevel

sys_tokenizer = Tokenizer.from_file('C:/Users/PC MOD/PolarisThink/bpe_tokenizer.json')
with open('C:/Users/PC MOD/PolarisThink/bpe_tokenizer.json', encoding='utf-8') as f:
    d = json.load(f)

vocab = d['model']['vocab']
merges = d['model']['merges']

# ByteLevel alphabet mapping
byte_encoder = {}
# Build GPT-2 style byte to char map
n = 0
for b in range(256):
    # Printable ASCII
    if (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255):
        byte_encoder[b] = chr(b)
    else:
        byte_encoder[b] = chr(256 + n)
        n += 1

byte_decoder = {v: k for k, v in byte_encoder.items()}

# Verify all 256 bytes are in vocab
byte_to_id = {}
for b in range(256):
    ch = byte_encoder[b]
    if ch in vocab:
        byte_to_id[b] = vocab[ch]
    else:
        print(f"Warning: byte {b} ({repr(ch)}) not in vocab!")

print(f"Found {len(byte_to_id)} / 256 initial bytes in vocab.")

# Build merge rules: (id_a, id_b) -> (rank, new_id)
merge_rules = {}
for rank, merge_item in enumerate(merges):
    if isinstance(merge_item, list) and len(merge_item) == 2:
        part_a, part_b = merge_item[0], merge_item[1]
    elif isinstance(merge_item, str):
        parts = merge_item.split(' ')
        part_a, part_b = parts[0], parts[1]
    else:
        continue
    
    if part_a in vocab and part_b in vocab:
        id_a = vocab[part_a]
        id_b = vocab[part_b]
        merged_str = part_a + part_b
        if merged_str in vocab:
            new_id = vocab[merged_str]
            merge_rules[(id_a, id_b)] = (rank, new_id)

print(f"Built {len(merge_rules)} merge rules.")

# Now test pure byte-based BPE encoding on a test sentence:
def bpe_encode(text):
    raw_bytes = text.encode('utf-8')
    tokens = [byte_to_id[b] for b in raw_bytes]
    
    while len(tokens) >= 2:
        # Find best merge pair
        best_rank = 1e9
        best_idx = None
        best_new_id = None
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i+1])
            if pair in merge_rules:
                rank, new_id = merge_rules[pair]
                if rank < best_rank:
                    best_rank = rank
                    best_idx = i
                    best_new_id = new_id
        
        if best_idx is None:
            break
        
        # Apply merge
        tokens = tokens[:best_idx] + [best_new_id] + tokens[best_idx+2:]
    
    return tokens

test_str = "Оно улыбнулось и "
custom_tokens = bpe_encode(test_str)
hf_tokens = sys_tokenizer.encode(test_str).ids

print("Custom Tokens:", custom_tokens)
print("HF Tokens:    ", hf_tokens)
print("Match exactly?", custom_tokens == hf_tokens)
