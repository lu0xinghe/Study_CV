#!/usr/bin/env python
# _*_ coding: utf-8 _*_
# @Time : 2025/7/8 15:35 
# @Author : luxinghe
# @Version：V 1.0
# @File : bi_he.py
# @desc :
import cv2
import numpy as np
from collections import defaultdict
def region_selection(image):
    """创建ROI掩码（仅关注车道区域）"""
    mask = np.zeros_like(image)
    height, width = image.shape[:2]
    # 定义梯形ROI（根据摄像头视角调整）
    vertices = np.array([[
        [width * 0.25, height * 0.75],  # 左下
        [width * 0.25, height * 0.25],  # 左上
        [width * 0.75, height * 0.25],  # 右上
        [width * 0.75, height * 0.75]  # 右下
    ]], dtype=np.int32)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(image, mask)

# 主处理循环
cap = cv2.VideoCapture(0)  # 替换为摄像头索引（如0）或视频路径
contour_tracker = defaultdict(int)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Canny边缘检测
    edges = cv2.Canny(blur, 50, 150)

    roi = region_selection(edges)

    # 3. 提取所有轮廓
    contours, _ = cv2.findContours(roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # 4. 创建空白画布用于绘制闭合轮廓
    closed_edges = np.zeros_like(roi)

    current_contour_features = []

    # 5. 筛选闭合轮廓并绘制
    for cnt in contours:
        # 计算轮廓起点与终点的欧氏距离
        start_point = tuple(cnt[0][0])
        end_point = tuple(cnt[-1][0])
        distance = np.linalg.norm(np.array(start_point) - np.array(end_point))

        # 判断是否闭合（距离≤2像素视为闭合）
        if distance <= 10:
            # 计算轮廓特征（使用面积+周长作为唯一标识）
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            feature = (round(area, -2), round(perimeter, -1))  # 四舍五入简化特征[2](@ref)

            current_contour_features.append(feature)
            contour_tracker[feature] += 1  # 增加出现次数

            # 仅当闭合次数 > 3 时绘制
            if contour_tracker[feature] > 3:#可以换成面积法
                cv2.drawContours(closed_edges, [cnt], -1, 255, thickness=1)
    for key in list(contour_tracker.keys()):
        if key not in current_contour_features:
            del contour_tracker[key]

    cv2.imshow("Original Edges", roi)
    cv2.imshow("Closed Edges", closed_edges)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
