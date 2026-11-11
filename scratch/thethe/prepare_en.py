# Английский корпус из докстрингов стандартной библиотеки Python + BPE-2048 для демо "the the".
import sys, os, json, struct, ast, warnings
warnings.filterwarnings("ignore")
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

OUT = os.path.dirname(os.path.abspath(__file__))
texts = []
# докстринги из исходников stdlib через ast: без импортов, ничего не запускается
for root, dirs, files in os.walk(os.path.join(sys.base_prefix, "Lib")):
    dirs[:] = [d for d in dirs if d not in ("site-packages", "test", "tests", "idlelib", "__pycache__")]
    for f in files:
        if not f.endswith(".py"):
            continue
        try:
            tree = ast.parse(open(os.path.join(root, f), encoding="utf-8").read())
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                d = ast.get_docstring(node)
                if d and len(d) > 80:
                    texts.append(d)
corpus = "\n\n".join(dict.fromkeys(texts))
# переносы и пунктуация в докстрингах частотнее " the": убираем, чтобы чемпионом стал именно " the"
import re
corpus = re.sub(r"\s+", " ", re.sub(r"[^a-z ]+", " ", corpus.lower())).strip()
corpus_path = os.path.join(OUT, "corpus_en.txt")
open(corpus_path, "w", encoding="utf-8").write(corpus)
words = corpus.lower().split()
print(f"corpus: {len(corpus):,} chars, {len(words):,} words, 'the' = {words.count('the')/len(words):.1%} of words")

tok = Tokenizer(BPE(unk_token="<unk>"))
tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
tok.decoder = ByteLevelDecoder()
tok.train([corpus_path], BpeTrainer(vocab_size=2048, special_tokens=["<unk>", "<bos>", "<eos>", "<pad>"], initial_alphabet=ByteLevel.alphabet()))
d = json.loads(tok.to_str())
vocab, merges = d["model"]["vocab"], d["model"]["merges"]

# тот же формат ассетов, что в prepare_bpe_assets_2048.py
byte_encoder, n = {}, 0
for b in range(256):
    if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255:
        byte_encoder[b] = chr(b)
    else:
        byte_encoder[b] = chr(256 + n); n += 1
byte_decoder = {v: k for k, v in byte_encoder.items()}
merge_list = []
for rank, mi in enumerate(merges):
    a, b = (mi[0], mi[1]) if isinstance(mi, list) else mi.split(" ")
    if a in vocab and b in vocab and a + b in vocab:
        merge_list.append([vocab[a], vocab[b], rank, vocab[a + b]])
inv = {v: k for k, v in vocab.items()}
id_to_bytes = [[] if i < 4 or i not in inv else [byte_decoder[c] for c in inv[i] if c in byte_decoder] for i in range(2048)]
json.dump({"vocab_size": 2048, "bos_token": 1, "eos_token": 2,
           "byte_to_id": [vocab[byte_encoder[b]] for b in range(256)],
           "merges": merge_list, "id_to_bytes": id_to_bytes},
          open(os.path.join(OUT, "bpe_assets_en.json"), "w", encoding="utf-8"))

ids = tok.encode(corpus).ids
open(os.path.join(OUT, "data_en.bin"), "wb").write(struct.pack(f"<{len(ids)}I", *ids))
the_id = vocab.get("Ġthe")
print(f"tokens: {len(ids):,}; token ' the' = {ids.count(the_id)/len(ids):.1%} of tokens")
