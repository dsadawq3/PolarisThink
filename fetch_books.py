import sys
import os
import re
import urllib.request

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

url = "http://lib.ru/KING/"
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read()
except Exception as e:
    print("Fetch error:", e)
    sys.exit(1)

# Try koi8-r or cp1251 or utf-8
for enc in ['koi8-r', 'cp1251', 'utf-8']:
    try:
        text = raw.decode(enc)
        if "Стивен" in text or "Кинг" in text:
            print(f"Decoded with {enc}")
            break
    except Exception:
        continue

# Find all links
links = re.findall(r'<a\s+href=["\']?([^"\'>\s]+)["\']?[^>]*>(.*?)</a>', text, re.IGNORECASE)
print(f"Total links found: {len(links)}")

for href, name in links:
    clean_name = re.sub(r'<[^>]+>', '', name).strip()
    if clean_name and not href.startswith('http') and not href.startswith('#') and not href.startswith('mailto'):
        print(f"{href:30} | {clean_name}")
        if len(href) > 2 and ('shining' in href.lower() or 'pet' in href.lower() or 'miser' in href.lower() or 'carrie' in href.lower() or 'king' in href.lower() or 'green' in href.lower() or 'it' in href.lower() or 'salem' in href.lower()):
            print("  ==> MATCH:", href, clean_name)

