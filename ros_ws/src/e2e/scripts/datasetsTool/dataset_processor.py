#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@文件        :dataset_processor.py
@说明        :合并数据增强与数据划分功能
         :1. 清理并重新生成增强数据集
         :2. 对原始数据进行亮度增强（5倍）
         :3. 划分训练集/验证集 (80%/20%)
         :4. 生成train.txt/val.txt

"""

import os
import cv2
import numpy as np
import random
from pathlib import Path

def main():
    # 配置参数
    src_folder = "../datasets"          # 原始数据文件夹
    dst_folder = "../datasets_aug"      # 增强数据输出文件夹
    train_ratio = 0.8                   # 训练集比例
    brightness_min = 0.5                # 亮度最小值
    brightness_max = 1.5                # 亮度最大值

    print("="*50)
    print("开始数据处理流程")
    print("="*50)

    # ======================
    # 步骤1: 清理并创建增强文件夹
    # ======================
    print(f"\n清理并创建增强数据文件夹: {dst_folder}")
    if os.path.exists(dst_folder):
        print(f"删除现有文件夹: {dst_folder}")
        for f in os.listdir(dst_folder):
            os.remove(os.path.join(dst_folder, f))
        os.rmdir(dst_folder)
    
    os.makedirs(dst_folder, exist_ok=True)
    print(f"已创建新文件夹: {dst_folder}")

    # ======================
    # 步骤2: 数据增强 (亮度调整)
    # ======================
    print("\n" + "="*50)
    print("开始亮度增强数据增强")
    print("="*50)
    
    # 获取所有原始jpg文件
    jpg_files = [f for f in os.listdir(src_folder) if f.endswith('.jpg')]
    if not jpg_files:
        raise FileNotFoundError("未找到任何jpg文件！请检查原始数据路径")
    
    print(f"找到 {len(jpg_files)} 张原始图像")
    
    # 定义亮度因子（5个均匀分布的值）
    brightness_factors = np.linspace(brightness_min, brightness_max, 5)
    
    # 生成增强图像
    new_index = 0
    for filename in sorted(jpg_files):
        # 解析转向角 (安全处理：从右分割取最后一部分)
        base_name = os.path.splitext(filename)[0]
        steering_angle = base_name.rsplit('_', 1)[-1]
        
        # 读取并预处理图像
        img_path = os.path.join(src_folder, filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"警告: 无法读取图像 {img_path}，跳过")
            continue
            
        # 统一调整为160x120尺寸
        img_resized = cv2.resize(img, (160, 120))
        
        # 生成5个亮度增强图像
        for factor in brightness_factors:
            img_aug = adjust_brightness(img_resized, factor)
            new_filename = f"{new_index}_{steering_angle}.jpg"
            cv2.imwrite(os.path.join(dst_folder, new_filename), img_aug)
            new_index += 1
    
    print(f"\n亮度增强完成！共生成 {new_index} 张增强图像")
    print(f"增强数据已保存至: {dst_folder}")

    # ======================
    # 步骤3: 数据集划分
    # ======================
    print("\n" + "="*50)
    print("开始数据集划分 (训练集:验证集 = 80%:20%)")
    print("="*50)
    
    # 获取增强后的所有图像
    aug_files = [f for f in os.listdir(dst_folder) if f.endswith('.jpg')]
    if not aug_files:
        raise FileNotFoundError("未找到增强后的图像文件！")
    
    print(f"找到 {len(aug_files)} 张增强图像")
    
    # 解析文件名中的转向角
    file_list = []
    for filename in aug_files:
        base_name = os.path.splitext(filename)[0]
        steering_angle = base_name.rsplit('_', 1)[-1]
        
        # 生成标准路径（Linux风格路径）
        img_path = os.path.join(dst_folder, filename).replace("\\", "/")
        file_list.append((img_path, steering_angle))
    
    # 划分数据集
    random.seed(256)
    random.shuffle(file_list)
    train_size = int(len(file_list) * train_ratio)
    
    train_list = file_list[:train_size]
    val_list = file_list[train_size:]
    
    print(f"训练集: {len(train_list)} 张 | 验证集: {len(val_list)} 张")
    
    # 生成训练/验证列表文件
    def create_data_list(file_list, output_path, mode):
        with open(output_path, 'w') as f:
            for img_path, angle in file_list:
                f.write(f"{img_path} {angle}\n")
        print(f"已生成 {mode}.txt: {output_path}")
    
    # 创建列表文件
    create_data_list(train_list, os.path.join(dst_folder, "train.txt"), "train")
    create_data_list(val_list, os.path.join(dst_folder, "val.txt"), "val")

    print("\n" + "="*50)
    print("数据处理流程完成！")
    print(f"增强数据: {dst_folder}")
    print(f"训练集: {len(train_list)} 张 | 验证集: {len(val_list)} 张")
    print("="*50)

def adjust_brightness(img, factor):
    """
    调整图像亮度（使用HSV空间V通道）
    :param img: 输入图像 (BGR)
    :param factor: 亮度因子 (0.5-1.5)
    :return: 增强后的图像
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

if __name__ == "__main__":
    main()