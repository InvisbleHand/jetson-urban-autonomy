#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@文件        :augment_brightness.py
@说明        :对指定文件夹中所有图像进行亮度增强，生成新的图像，并保持文件名中转向角数据不变。
         :每张图像生成5张增强图，亮度因子均匀覆盖设定范围。
@作者        :your_name
@日期        :2025-XX-XX
"""

import os
import cv2
import numpy as np

# 指定原始数据文件夹和目标文件夹
src_folder = "../datasets/"        # 原始数据所在文件夹
dst_folder = "../datasets_aug"     # 增强后数据保存到此文件夹

# 如果目标文件夹不存在，则创建
if not os.path.exists(dst_folder):
    os.makedirs(dst_folder)

# 设置亮度增强因子范围（模拟日常光照变化，避免极端情况）
BRIGHTNESS_MIN = 0.5
BRIGHTNESS_MAX = 1.5
#0.5 - 1.5 表示增强50%到减弱50%变化

def adjust_brightness(img, factor):
    """
    调整图像亮度：
      1. 将图像转换为 HSV
      2. 对 V 通道乘以因子 factor
      3. clip到 [0, 255]
      4. 转换回 BGR
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = hsv[:, :, 2] * factor
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    hsv = hsv.astype(np.uint8)
    bright_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bright_img

# 获取源文件夹中所有的jpg文件
file_list = sorted([f for f in os.listdir(src_folder) if f.endswith('.jpg')])

if not file_list:
    print("没有找到jpg文件！")
    exit()

print(f"共找到 {len(file_list)} 张图片，开始进行数据增强...")

new_index = 0  # 新的索引起始值

# 定义5个均匀插值的亮度因子
factors = np.linspace(BRIGHTNESS_MIN, BRIGHTNESS_MAX, 5)

for f in file_list:
    # 文件名格式："{index}_{steering_angle}.jpg"
    parts = f.split('_')
    if len(parts) < 2:
        print(f"文件名格式不正确，跳过: {f}")
        continue
    # 保留原始标签不变
    steering_angle_str = parts[1].replace('.jpg', '')

    src_path = os.path.join(src_folder, f)
    img = cv2.imread(src_path)
    if img is None:
        print(f"无法读取图像: {src_path}")
        continue

    # 先统一调整为训练/推理时的尺寸 160×120
    img_resized = cv2.resize(img, (160, 120))

    # 针对每张图片生成5个增强图像
    for factor in factors:
        img_aug = adjust_brightness(img_resized, factor)
        new_fname = f"{new_index}_{steering_angle_str}.jpg"
        dst_path = os.path.join(dst_folder, new_fname)
        cv2.imwrite(dst_path, img_aug)
        print(f"{new_fname} --> 亮度因子 = {factor:.2f}")
        new_index += 1

print("数据增强完成。")
