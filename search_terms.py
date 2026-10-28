import sys
import re

sys.stdout.reconfigure(encoding='utf-8')
with open(r'C:\Users\PC MOD\Downloads\King_Stiven_Ono.txt', encoding='utf-8') as f:
    text = f.read()

terms = ['взнос', 'набегающ', 'доли', 'вердикт', 'процент', 'банк', 'долг', 'двадцать восемь', 'камин']
for t in terms:
    matches = list(re.finditer(t, text, re.IGNORECASE))
    print(f'Term "{t}": {len(matches)} occurrences')
    for m in matches[:2]:
        snip = text[max(0, m.start()-60):min(len(text), m.end()+60)].replace('\n', ' ')
        print(f'   -> "...{snip}..."')
