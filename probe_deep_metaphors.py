import subprocess
import json
import re
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

PROMPTS = [
    "Отец Беверли подошел к раковине с кровью и ",
    "Черепаха не могла помочь детям, потому что ",
    "Фотография в старом альбоме Дерри ожила, и ",
    "В китайском ресторане печенье с предсказаниями ",
    "Стэнли заглянул внутрь водонапорной башни и ",
    "Майк Хэнлон открыл дневник Дерри и записал: ",
    "Патрик открыл дверцу старого холодильника на свалке и ",
    "Билл сел на велосипед Сильвер и крикнул: "
]

EXE = r"C:\Users\PC MOD\PolarisThink\target\release\PolarisThink.exe"
CKPT = r"checkpoints\polaris_model_step_600.bin"

# Load book text for frequency lookup
with open(r"C:\Users\PC MOD\Downloads\King_Stiven_Ono.txt", encoding="utf-8", errors="replace") as f:
    book_text = f.read()

results = []

for prompt in PROMPTS:
    cmd = [
        EXE, "generate",
        "--checkpoint", CKPT,
        "--hidden-dim", "256",
        "--intermediate-dim", "192",
        "--num-layers", "4",
        "--num-heads", "4",
        "--prompt", prompt,
        "--max-tokens", "140",
        "--temperature", "0.45",
        "--repetition-penalty", "1.30",
        "--vocab-penalty", "3.5",
        "--min-p", "0.05"
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = proc.stdout
        m = re.search(r'Generated:\s*"(.*?)"', out, re.DOTALL)
        if m:
            gen_text = m.group(1).replace("\n", " ").strip()
            # Analyze words in generated text
            words = re.findall(r'[а-яёА-ЯЁ]{3,}', gen_text)
            rare_words = []
            for w in words:
                count = len(re.findall(re.escape(w.lower()), book_text, re.IGNORECASE))
                if 1 <= count <= 5:
                    rare_words.append((w, count))
            
            print(f"\n=======================================================")
            print(f"Промпт: \"{prompt}\"")
            print(f"Вывод : \"{gen_text}\"")
            if rare_words:
                print(f"💎 Редчайшие слова романа (1-5 вхождений во всей книге):")
                for w, c in rare_words:
                    print(f"   • {w} (встречается всего {c} раз во всем романе!)")
    except Exception as e:
        print(f"Error: {e}")
