"""
food_utils.py — notebook 與 image_module 共用的函式
"""
import json
import platform

import numpy as np
import pandas as pd

from config import IMG_SIZE, RESULTS_JSON, CLASS_NAMES_CSV, FOOD101_DIR


def setup_chinese_font():
    """讓 matplotlib 能顯示中文"""
    import matplotlib.pyplot as plt
    system = platform.system()
    fonts = {"Windows": ["Microsoft JhengHei", "Microsoft YaHei"],
             "Darwin": ["PingFang TC", "Heiti TC"]}.get(system, ["Noto Sans CJK TC", "WenQuanYi Zen Hei"])
    plt.rcParams["font.sans-serif"] = fonts + plt.rcParams["font.sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


def save_result(key, value):
    """把數字結果寫進 results/results.json(簡報用)"""
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    data[key] = value
    RESULTS_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_results():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}


def load_classes():
    """101 個類別(英文，依 Food-101 官方 classes.txt 的順序 = 模型輸出的順序)與中文名"""
    classes = (FOOD101_DIR / "meta" / "classes.txt").read_text(encoding="utf-8").split()
    zh = pd.read_csv(CLASS_NAMES_CSV, encoding="utf-8-sig").set_index("food_name").name_zh.to_dict()
    return classes, {c: zh.get(c, c) for c in classes}


def center_crop_square(pil_image):
    """裁出中間的正方形(短邊為邊長)。直式 / 橫式照片直接縮成 224×224 會變形，
    Food-101 的照片大多是正方形，裁正方形比較接近模型學過的樣子(測試集抽樣：非正方形照片 59.8% → 61.9%)"""
    w, h = pil_image.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return pil_image.crop((left, top, left + s, top + s))


def image_to_array(pil_image):
    """PIL 圖片 → (224, 224, 3) float32，數值 0~255"""
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    return np.asarray(img, dtype="float32")


def build_feature_extractor():
    """凍結的 MobileNetV2(imagenet)：輸入 0~255 圖片 → 1280 維特徵"""
    from tensorflow import keras
    from tensorflow.keras import layers
    base = keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False,
                                          weights="imagenet", pooling="avg")
    base.trainable = False
    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)   # 0~255 → -1~1
    return keras.Model(inputs, base(x, training=False), name="mobilenetv2_features")
