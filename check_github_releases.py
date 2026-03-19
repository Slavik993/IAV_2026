import urllib.request
import json

repos = [
    ('akanametov/yolov8-face', 'https://api.github.com/repos/akanametov/yolov8-face/releases'),
    ('keremberke/yolov8-license-plate', 'https://api.github.com/repos/keremberke/yolov8-license-plate/releases'),
]

for name, url in repos:
    try:
        with urllib.request.urlopen(url) as r:
            data = json.load(r)
        print(f"{name}: {len(data)} releases")
        for rel in data[:5]:
            print("  ", rel.get('tag_name'), "assets:", [a['name'] for a in rel.get('assets', [])])
    except Exception as e:
        print(f"{name} error: {e}")
