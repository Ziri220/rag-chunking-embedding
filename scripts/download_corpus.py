import requests, re, pathlib, time

TITLES = [
    "Sécurité des systèmes d'information", "Cryptographie", "Cryptographie asymétrique",
    "Fonction de hachage cryptographique", "Pare-feu (informatique)", "Hameçonnage",
    "Rançongiciel", "Authentification forte", "Infrastructure à clés publiques",
    "Transport Layer Security", "Réseau privé virtuel", "Système de détection d'intrusion",
    "Attaque par déni de service", "Injection SQL", "Logiciel malveillant",
]
OUT = pathlib.Path("data/raw"); OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session()
S.headers["User-Agent"] = "TP-RAG-FSSM/1.0 (student project; contact: email@example.com)"

def fetch(title, tries=5):
    for n in range(tries):
        try:
            r = S.get("https://fr.wikipedia.org/w/api.php", params={
                "action": "query", "format": "json", "prop": "extracts",
                "explaintext": 1, "redirects": 1, "titles": title}, timeout=30)
            if r.status_code == 200:
                return next(iter(r.json()["query"]["pages"].values())).get("extract")
            print(f"  retry {n+1} (HTTP {r.status_code})")
        except Exception as e:
            print(f"  retry {n+1} ({type(e).__name__})")
        time.sleep(3 * (n + 1))
    return None

for i, t in enumerate(TITLES, 1):
    slug = re.sub(r"\W+", "_", t.lower()).strip("_")[:40]
    path = OUT / f"doc{i:02d}_{slug}.txt"
    if path.exists():
        print("EXISTS", t); continue
    text = fetch(t)
    if not text:
        print("SKIP", t); continue
    path.write_text(text, encoding="utf-8")
    print("OK", t, len(text))
    time.sleep(1.5)