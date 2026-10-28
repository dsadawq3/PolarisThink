import sys
import re
import urllib.request

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

url = "https://royallib.com/author/king_stiven.html"
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode('cp1251', errors='ignore')
        matches = re.findall(r'href="([^"]*?/book/[^"]*?\.html)">([^<]+)</a>', html)
        print("Total book links found:", len(matches))
        for link, title in matches[:25]:
            print(f"{link:50} | {title}")
except Exception as e:
    print("Error:", e)
