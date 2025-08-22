import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image

def Bextraction(img, kernel_radius=None):
    """自适应边界提取函数"""
    img_np = img[0].numpy().astype(np.uint8)
    
    if kernel_radius is None:
        current = img_np.copy()
        adaptive_radius = 0
        erosion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        while np.any(current):
            current = cv2.erode(current, erosion_kernel)
            adaptive_radius += 1
        kernel_radius = max(1, int(adaptive_radius * 0.7))
    
    def create_diamond_kernel(r):
        size = 2*r + 1
        kernel = np.zeros((size, size), dtype=np.uint8)
        y, x = np.ogrid[-r:r+1, -r:r+1]
        kernel[np.abs(x) + np.abs(y) <= r] = 1
        return kernel
    
    kernel = create_diamond_kernel(kernel_radius)
    dilated = cv2.dilate(img_np, kernel)
    boundary = dilated - img_np
    
    return torch.tensor(boundary[np.newaxis, ...])

def process_images(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
    
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('png', 'jpg', 'jpeg')):
            img_path = os.path.join(input_folder, filename)
            img = Image.open(img_path)
            img_tensor = transform(img)
            boundary_tensor = Bextraction(img_tensor)
            
            boundary_np = boundary_tensor.squeeze().numpy().astype(np.uint8) * 255
            boundary_img = Image.fromarray(boundary_np)
            boundary_img.save(os.path.join(output_folder, filename))

def main():
    base_dir = 'ROS-main-bam/CamCrack789'
    sets = ['train', 'val', 'test']
    
    for s in sets:
        input_folder = os.path.join(base_dir, s, 'label')
        output_folder = os.path.join(base_dir, s, 'boundary')
        process_images(input_folder, output_folder)

if __name__ == "__main__":
    main()