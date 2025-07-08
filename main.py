import cv2
import numpy as np





def edge_enhanced_nlm(image, h=10, template_size=7, search_size=21):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 梯度计算（边缘检测）
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    # NLM降噪
    denoised = cv2.fastNlMeansDenoising(gray, None, h, template_size, search_size)

    # 融合边缘信息
    alpha = 0.3  # 边缘增强系数
    result = cv2.addWeighted(denoised, 1 - alpha, gray, alpha, 0)
    return result

# 主处理循环
cap = cv2.VideoCapture(0)  # 替换为摄像头索引（如0）或视频路径

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 1. 灰度化 + 高斯模糊
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Canny边缘检测
    edges = cv2.Canny(blur, 50, 150)

    # 3. ROI区域选择


    # 4. 霍夫变换检测直线
    lines = cv2.HoughLinesP(roi, rho=1, theta=np.pi / 180, threshold=20,
                            minLineLength=20, maxLineGap=300)

    # 5. 绘制车道线
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

    cv2.imshow("Lane Detection", edges)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()