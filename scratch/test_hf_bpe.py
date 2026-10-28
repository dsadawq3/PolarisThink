import json
from tokenizers import Tokenizer

t = Tokenizer.from_file('C:/Users/PC MOD/PolarisThink/bpe_tokenizer.json')
with open('C:/Users/PC MOD/PolarisThink/bpe_tokenizer.json', encoding='utf-8') as f:
    d = json.load(f)

vocab = d['model']['vocab']
merges = d['model']['merges']

# In BPE, special tokens are 0: <unk>, 1: <bos>, 2: <eos>, 3: <pad>
# Byte tokens are individual characters in vocab
print(f"Vocab count: {len(vocab)}, Merges count: {len(merges)}")

# Let's inspect how HuggingFace tokenizes
test_text = "Оно улыбнулось и "
enc = t.encode(test_text)
print("HF Tokens:", enc.ids)
print("HF Tokens decoded:", [t.decode([x]) for x in enc.ids])
print("HF Full decode:", t.decode(enc.ids))
