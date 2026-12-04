"""
image_module — 影像辨識模組(食物照片 → 食材、份量、熱量、營養素)

用法：
    from image_module import recognize, compute_nutrition
"""
from .recognizer import recognize, compute_nutrition

__all__ = ["recognize", "compute_nutrition"]
