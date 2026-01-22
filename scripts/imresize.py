import cv2
import numpy as np
import os
import glob
from basicsr.utils.matlab_functions import imresize


def main():
    # ================= 配置区域 =================
    input_folder = '/root/autodl-tmp/redpic/bicubic2/Urban100'
    output_folder = '/root/autodl-tmp/redpic/Bicubic/Urban100'

    scale = 4
    # ===========================================

    # 1. 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)

    # 2. 获取所有图片文件
    img_list = sorted(glob.glob(os.path.join(input_folder, '*')))

    # 扩展支持的文件类型检查
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif'}
    img_list = [f for f in img_list if os.path.splitext(f)[-1].lower() in extensions]

    print(f"Found {len(img_list)} images in {input_folder}")
    print(f"Upscaling by x{scale} using MATLAB-style Bicubic...")

    for idx, img_path in enumerate(img_list):
        # 获取文件名
        base_name = os.path.basename(img_path)

        # 3. 读取图片
        img_lr = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

        if img_lr is None:
            print(f"Error reading {img_path}")
            continue

        # 4. 数据类型转换: uint8 (0-255) -> float32 (0-1)
        # 必须转为 float，否则计算精度会丢失
        img_lr = img_lr.astype(np.float32) / 255.

        # 5. 执行 Bicubic 上采样
        try:
            # ============================================================
            # 【修正点】：直接传入 scale，不要写 scale_factor=
            # BasicSR 的定义是 def imresize(img, scale, ...):
            # ============================================================
            img_sr = imresize(img_lr, scale)

        except Exception as e:
            print(f"Error resizing {base_name}: {e}")
            continue

        # 6. 转回 uint8 (0-255)
        # clip 截断防止溢出，round 四舍五入
        img_sr = (img_sr * 255.).clip(0, 255).round().astype(np.uint8)

        # 7. 保存图片
        save_path = os.path.join(output_folder, base_name)
        cv2.imwrite(save_path, img_sr)

        if (idx + 1) % 10 == 0:
            print(f"Processed {idx + 1}/{len(img_list)}: {base_name}")

    print(f"Done! Results saved to: {output_folder}")


if __name__ == '__main__':
    main()