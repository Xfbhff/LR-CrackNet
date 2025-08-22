import os
from PIL import Image, ImageDraw

def find_and_mark_squares(img_gray_path, img_color_path, output_folder, square_size=48, threshold=24):
    """
    查找灰度图中像素值为255的点，并在彩色图相应位置标记正方形。
    :param img_gray_path: 灰度图像路径。
    :param img_color_path: 彩色图像路径。
    :param output_folder: 输出文件夹路径。
    :param square_size: 正方形边长，默认是48。
    :param threshold: 跳过距离最近标记点小于threshold的点。
    """
    with Image.open(img_gray_path).convert('L') as img_gray:
        with Image.open(img_color_path) as img_color:
            draw = ImageDraw.Draw(img_color)
            marked_points = []
            
            width, height = img_gray.size
            
            for y in range(height):
                for x in range(width):
                    if img_gray.getpixel((x, y)) == 255:
                        should_skip = False
                        for px, py in marked_points:
                            if abs(px - x) < threshold and abs(py - y) < threshold:
                                should_skip = True
                                break
                        if not should_skip:
                            marked_points.append((x, y))
                            # 绘制正方形
                            x1 = max(x - square_size // 2, 0)
                            y1 = max(y - square_size // 2, 0)
                            x2 = min(x1 + square_size, img_color.width)
                            y2 = min(y1 + square_size, img_color.height)
                            draw.rectangle([x1, y1, x2, y2], fill="black")
            
            # 保存结果
            img_color.save(os.path.join(output_folder, os.path.basename(img_color_path)))

def process_images(src_folder_gray, src_folder_color, dest_folder):
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)

    for filename in os.listdir(src_folder_gray):
        if filename.endswith('.png'):
            find_and_mark_squares(
                os.path.join(src_folder_gray, filename),
                os.path.join(src_folder_color, filename),
                dest_folder
            )

# 调用函数
folder1 = "./Dataset/train/label"
folder2 = "./Dataset/train/image"
output_folder = "./Dataset/supervised/image"

process_images(folder1, folder2, output_folder)