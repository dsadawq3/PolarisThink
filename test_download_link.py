import sys
import re
import urllib.request

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

url = "https://royallib.com/book/king_stiven/mertvaya_zona.html"
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode('cp1251', errors='ignore')
        for l in set(re.findall(r'href=["\']([^"\']+)["\']', html)):
            if any(ext in l.lower() for ext in ['txt', 'zip', 'fb2', 'download', 'read']):
                print(l)
except Exception as e:
    print("Error:", e)
