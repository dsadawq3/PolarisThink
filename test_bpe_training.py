import sys
import json
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

sys.stdout.reconfigure(encoding='utf-8')

# Initialize BPE tokenizer
tokenizer = Tokenizer(BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=1024,
    special_tokens=["<unk>", "<bos>", "<eos>", "<pad>"],
    initial_alphabet=ByteLevel.alphabet()
)

print("Training BPE with vocab_size=1024 on King_Stiven_Ono.txt...")
tokenizer.train(["C:/Users/PC MOD/Downloads/King_Stiven_Ono.txt"], trainer)

# Test encoding
sample = "Начало этому ужасу, который не закончится еще двадцать восемь лет, положил сложенный из газетного листа кораблик."
encoded = tokenizer.encode(sample)
print(f"Sample length: {len(sample)} chars, {len(sample.encode('utf-8'))} bytes")
print(f"BPE tokens count: {len(encoded.ids)}")
print(f"Tokens: {encoded.tokens[:15]}")
print(f"Decoded: {tokenizer.decode(encoded.ids)}")

# Save tokenizer
tokenizer.save("C:/Users/PC MOD/PolarisThink/bpe_tokenizer.json")
print("Saved to C:/Users/PC MOD/PolarisThink/bpe_tokenizer.json")
