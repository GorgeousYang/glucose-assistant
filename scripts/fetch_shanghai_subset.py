import json
import os
import requests

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "shanghai_t2dm",
)
os.makedirs(OUT_DIR, exist_ok=True)

# Inspect yanjunCC/cgm-agent-release repo tree for cleaned ShanghaiT2DM CSVs (MIT license)
api_url = "https://api.github.com/repos/yanjunCC/cgm-agent-release/git/trees/main?recursive=1"
r = requests.get(api_url, timeout=20, headers={"User-Agent": "GlycoBridge-DataLoader"})
r.raise_for_status()
tree = r.json().get("tree", [])
csv_paths = [item["path"] for item in tree if item["path"].lower().endswith(".csv") and "shanghai" in item["path"].lower() or (item["path"].lower().endswith(".csv") and "p" in item["path"].lower())]
print("Found CSV candidates:", csv_paths[:20])

downloaded = []
for p in csv_paths[:6]:
    raw_url = f"https://raw.githubusercontent.com/yanjunCC/cgm-agent-release/main/{p}"
    resp = requests.get(raw_url, timeout=20)
    if resp.status_code == 200 and len(resp.text) > 500:
        fname = os.path.basename(p)
        out_path = os.path.join(OUT_DIR, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(resp.text)
        downloaded.append({"file": fname, "bytes": len(resp.text), "first_line": resp.text.splitlines()[0][:120]})

print(json.dumps(downloaded, ensure_ascii=False, indent=2))
