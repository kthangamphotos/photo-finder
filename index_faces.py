#!/usr/bin/env python3
"""
Index faces in a public Google Drive folder and write index.json.
Incremental: photos already in --prev are skipped, deleted photos are dropped.

Usage:
    python index_faces.py --folder FOLDER_ID --key API_KEY --out index.json
    (or set the DRIVE_API_KEY environment variable instead of --key)
"""
import argparse, io, json, os, sys, time
import numpy as np
import requests
from PIL import Image, ImageOps
import face_recognition

API = "https://www.googleapis.com/drive/v3/files"
MAX_SIDE = 1600


def list_images(folder, key):
    files, token = [], None
    while True:
        params = {
            "q": f"'{folder}' in parents and trashed=false and mimeType contains 'image/'",
            "fields": "nextPageToken,files(id,name)",
            "pageSize": 1000,
            "key": key,
        }
        if token:
            params["pageToken"] = token
        r = requests.get(API, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        files += data["files"]
        token = data.get("nextPageToken")
        if not token:
            return files


def download(file_id, key, tries=4):
    for i in range(tries):
        try:
            r = requests.get(f"{API}/{file_id}", params={"alt": "media", "key": key}, timeout=120)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            time.sleep(2 ** i)
    return None


def load_prev(path):
    if path and os.path.exists(path):
        try:
            with open(path) as fh:
                return {p["id"]: p for p in json.load(fh).get("photos", [])}
        except (ValueError, KeyError):
            print("Previous index unreadable, starting fresh")
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--key", default=os.environ.get("DRIVE_API_KEY"))
    ap.add_argument("--out", default="index.json")
    ap.add_argument("--prev", default=None, help="existing index.json to reuse")
    ap.add_argument("--title", default="Event photos")
    ap.add_argument("--model", default="hog", choices=["hog", "cnn"])
    ap.add_argument("--upsample", type=int, default=1)
    a = ap.parse_args()
    if not a.key:
        sys.exit("No API key. Use --key or set DRIVE_API_KEY.")

    prev = load_prev(a.prev)
    files = list_images(a.folder, a.key)
    print(f"Drive has {len(files)} images; {len(prev)} already indexed")
    photos, new, total_faces = [], 0, 0

    for n, f in enumerate(files, 1):
        if f["id"] in prev:
            photos.append(prev[f["id"]])
            continue
        raw = download(f["id"], a.key)
        if raw is None:
            print(f"[{n}/{len(files)}] skipped (download failed): {f['name']}")
            continue
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        except Exception:
            print(f"[{n}/{len(files)}] skipped (unreadable): {f['name']}")
            continue
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        arr = np.array(img)
        locs = face_recognition.face_locations(arr, number_of_times_to_upsample=a.upsample, model=a.model)
        encs = face_recognition.face_encodings(arr, locs)
        photos.append({
            "id": f["id"],
            "name": f["name"],
            "faces": [[round(float(x), 3) for x in e] for e in encs],
        })
        new += 1
        total_faces += len(encs)
        print(f"[{n}/{len(files)}] NEW {f['name']}: {len(encs)} face(s)")

    with open(a.out, "w") as fh:
        json.dump({"title": a.title, "photos": photos}, fh, separators=(",", ":"))
    print(f"Done. {len(photos)} photos total, {new} new ({total_faces} new faces) -> {a.out}")


if __name__ == "__main__":
    main()
