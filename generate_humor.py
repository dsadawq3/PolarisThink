import subprocess
import json
import re
import os

PROMPTS = [
    "Оно улыбнулось и ",
    "Джорджи заглянул в люк и ",
    "Клоун протянул шарик: ",
    "Билл заикался: ",
    "В канализации плавали ",
    "Мальчик испугался, потому что ",
    "Эдди достал ингалятор и ",
    "Беверли посмотрела на ",
    "В темной комнате сидел ",
    "Кровь капала из раковины, а ",
    "Потому что когда человек ",
    "Полицейский спросил у клоуна: ",
    "Ричи пошутил: ",
    "Генри Бауэрс достал нож и ",
    "Половина города Дерри "
]

TEMPS = [0.50, 0.70]
CHECKPOINTS = [
    ("step_1200", r"C:\Users\PC MOD\checkpoints\polaris_model_step_1200.bin"),
    ("step_400", r"C:\Users\PC MOD\checkpoints\polaris_model_step_400.bin"),
]

EXE = r"C:\Users\PC MOD\PolarisThink\target\release\PolarisThink.exe"

results = []

for ckpt_name, ckpt_path in CHECKPOINTS:
    if not os.path.exists(ckpt_path):
        continue
    for temp in TEMPS:
        for prompt in PROMPTS:
            cmd = [
                EXE, "generate",
                "--checkpoint", ckpt_path,
                "--hidden-dim", "128",
                "--intermediate-dim", "256",
                "--num-layers", "3",
                "--num-heads", "2",
                "--prompt", prompt,
                "--max-tokens", "140",
                "--temperature", str(temp),
                "--repetition-penalty", "1.12"
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
                out = proc.stdout
                # Extract Generated: "..."
                m = re.search(r'Generated:\s*"(.*?)"', out, re.DOTALL)
                if m:
                    gen_text = m.group(1).replace("\n", " ").strip()
                    results.append({
                        "checkpoint": ckpt_name,
                        "temperature": temp,
                        "prompt": prompt,
                        "text": gen_text
                    })
                    print(f"[{ckpt_name} | T={temp}] {prompt} -> {gen_text}")
                else:
                    # fallback
                    print(f"[{ckpt_name} | T={temp}] RAW: {out[-150:]}")
            except Exception as e:
                print(f"Error running: {e}")

with open(r"C:\Users\PC MOD\generated_samples.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\nDone! Saved {len(results)} samples.")
