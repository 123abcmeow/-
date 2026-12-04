"""
scripts/download_nutrition5k.py — 只下載 Nutrition5k 的「俯拍 RGB 照片 + metadata + 官方切分清單」

來源：官方 Google Cloud Storage 公開 bucket(google-research-datasets/Nutrition5k)
不下載：側拍影片(side_angles)、深度圖(depth_raw.png / depth_color.png)
大小：rgb.png 3,490 張約 1.45 GB，metadata 約 2.6 MB(2026-12-01 實測)
存放：raw/nutrition5k/(保留官方的資料夾結構)

執行(在專案根目錄)：
    .venv\\Scripts\\python scripts\\download_nutrition5k.py
可以中斷後重跑：已下載且大小正確的檔案會跳過。不需要安裝 gsutil。
"""
import json
import shutil
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "raw" / "nutrition5k"

BUCKET = "nutrition5k_dataset"
PREFIX = "nutrition5k_dataset/"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FILE_URL = f"https://storage.googleapis.com/{BUCKET}/"
WORKERS = 16


def list_objects(prefix):
    """列出 bucket 裡某個前綴底下的所有檔案(名稱與大小)"""
    items, token = [], None
    while True:
        q = {"prefix": prefix, "maxResults": 1000, "fields": "items(name,size),nextPageToken"}
        if token:
            q["pageToken"] = token
        with urllib.request.urlopen(LIST_API + "?" + urllib.parse.urlencode(q), timeout=60) as r:
            d = json.load(r)
        items += d.get("items", [])
        token = d.get("nextPageToken")
        if not token:
            return items


def wanted():
    """要下載的檔案：metadata、dish_ids(含官方切分)、俯拍 rgb.png"""
    objs = []
    for sub in ["metadata/", "dish_ids/"]:
        objs += list_objects(PREFIX + sub)
    objs += [o for o in list_objects(PREFIX + "imagery/realsense_overhead/")
             if o["name"].endswith("/rgb.png")]
    return [(o["name"], int(o["size"])) for o in objs if not o["name"].endswith("/")]


def fetch(name, size):
    dest = OUT_DIR / name[len(PREFIX):]
    if dest.exists() and dest.stat().st_size == size:
        return "skip", size
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(FILE_URL + urllib.parse.quote(name), timeout=120) as r, \
                    open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if tmp.stat().st_size != size:
                raise IOError(f"大小不符 {tmp.stat().st_size} != {size}")
            tmp.replace(dest)
            return "ok", size
        except Exception as e:  # 網路不穩就重試
            err = e
            time.sleep(2 * (attempt + 1))
    return f"fail: {err}", 0


def main():
    todo = wanted()
    total = sum(s for _, s in todo)
    free = shutil.disk_usage(ROOT).free
    print(f"要下載 {len(todo)} 個檔案，共 {total/1e9:.2f} GB；硬碟剩 {free/1e9:.1f} GB", flush=True)
    if free < total + 3e9:
        sys.exit("硬碟空間不足(下載後至少要留 3 GB)，停止")

    t0, done_bytes, fails, n = time.time(), 0, [], 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fetch, nm, s): nm for nm, s in todo}
        for fut in as_completed(futs):
            status, b = fut.result()
            n += 1
            done_bytes += b
            if status.startswith("fail"):
                fails.append((futs[fut], status))
            if n % 250 == 0 or n == len(todo):
                mins = (time.time() - t0) / 60
                print(f"{n}/{len(todo)} 檔  {done_bytes/1e9:.2f} GB  {mins:.1f} 分鐘", flush=True)

    print(f"完成：{len(todo) - len(fails)} 成功，{len(fails)} 失敗，耗時 {(time.time()-t0)/60:.1f} 分鐘")
    for nm, st in fails[:20]:
        print("  失敗：", nm, st)
    if fails:
        sys.exit("有檔案下載失敗，請重跑本程式(會自動續傳)")


if __name__ == "__main__":
    main()
