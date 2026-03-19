import urllib.request
import urllib.error


def check(url):
    try:
        with urllib.request.urlopen(url) as r:
            print(url, 'OK', r.getcode(), 'len', len(r.read()))
            return True
    except urllib.error.HTTPError as e:
        print(url, 'HTTP', e.code)
    except Exception as e:
        print(url, 'ERR', e)
    return False

# Face model candidates
base_face = 'https://github.com/akanametov/yolov8-face/releases/download/'
tags = ['v0.0.0','v0.0.1','v0.0.2','v0.0.3','v0.1.0','v1.0.0','v1.0.1','v1.0.2']
for t in tags:
    url = f"{base_face}{t}/yolov8n-face.pt"
    if check(url):
        break

# Plate model candidates
base_plate = 'https://github.com/keremberke/yolov8-license-plate/releases/download/'
tags = ['v1.0','v1.0.1','v1.0.2','v1.0.3','v1.1.0','v2.0.0']
for t in tags:
    url = f"{base_plate}{t}/yolov8n-license-plate.pt"
    if check(url):
        break
