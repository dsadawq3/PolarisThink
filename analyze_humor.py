import json
import re
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'C:\Users\PC MOD\generated_samples.json', encoding='utf-8') as f:
    samples = json.load(f)

# Load book words
with open(r'C:\Users\PC MOD\Downloads\King_Stiven_Ono.txt', encoding='utf-8', errors='replace') as f:
    book_text = f.read().lower()

book_words = set(re.findall(r'[а-яё]+', book_text))
print(f"Loaded {len(book_words)} unique dictionary words from the book.\n")

print("="*80)
print("  ТОП ПЕРЛОВ И НЕЙРО-МУТАЦИЙ POLARISTHINK (574K PARAMETERS ON RX 580)")
print("="*80)

for i, s in enumerate(samples, 1):
    text = s['text'].replace('\ufffd', '')
    # find words in text
    words = re.findall(r'[а-яёА-ЯЁ]{3,}', text)
    invented = [w for w in words if w.lower() not in book_words]
    
    print(f"\n--- [{i}] Чекпоинт: {s['checkpoint']} | T={s['temperature']} ---")
    print(f"Промпт: \"{s['prompt']}\"")
    print(f"Текст : {text}")
    if invented:
        print(f"🔥 ВЫДУМАННЫЕ СЛОВА / ХИМЕРЫ: {', '.join(invented)}")
