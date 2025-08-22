import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import torch.nn as nn
import torch.nn.functional as F
class FFTWithGaussianHighPass(nn.Module):
    def __init__(self, cutoff_frequency=5):
        super(FFTWithGaussianHighPass, self).__init__()
        self.cutoff_frequency = cutoff_frequency  # 截止频率参数

    import torch

    def forward(self, x):
        # 傅里叶变换
        fft = torch.fft.fftn(x)

        # 将零频率分量移动到频谱中心
        fft_shifted = torch.fft.fftshift(fft)

        # 获取输入张量的尺寸
        rows, cols = fft_shifted.shape[-2], fft_shifted.shape[-1]
        crow, ccol = rows // 2, cols // 2

        # 创建高斯高通滤波器掩码
        y, x = torch.meshgrid(torch.arange(rows) - crow, torch.arange(cols) - ccol)
        mask = 1 - torch.exp(-(x ** 2 + y ** 2) / (2 * (self.cutoff_frequency ** 2)))

        # 确保mask与fft_shifted有相同的维度
        for _ in range(len(fft_shifted.shape) - 2):
            mask = mask.unsqueeze(0)

        # 应用高斯高通滤波器掩码
        filtered_fft = fft_shifted * mask.to(fft_shifted.device)

        # 将零频率分量移回原来的位置
        filtered_fft_shifted_back = torch.fft.ifftshift(filtered_fft)

        # 逆傅里叶变换
        out = torch.fft.ifftn(filtered_fft_shifted_back)

        # 提取实部
        out_real = torch.real(out)

        return out_real

# 加载图像
def load_image(image_path, transform=None):
    image = Image.open(image_path).convert('L')  # 转换为灰度图像
    if transform:
        image = transform(image)
    return image

# 保存处理后的图像
def save_processed_image(image_tensor, output_path):
    # 将张量转换为PIL图像并保存
    processed_image = Image.fromarray(np.uint8(image_tensor))
    processed_image.save(output_path)

# 图像预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((256, 256))  # 根据需要调整大小
])

# 加载图像
image_path = '/root/autodl-tmp/ROS-main/Dataset/train/image/1_001.png'  # 替换为您的图像路径
original_image = load_image(image_path, transform)

# 将图像转换为批次形式 (batch_size, channels, height, width)
input_tensor = original_image.unsqueeze(0)

# 初始化模型
model = FFTWithGaussianHighPass(cutoff_frequency=1)

# 应用模型
output_tensor = model(input_tensor)

# 将输出张量转换为numpy数组以便于保存
processed_image = output_tensor.squeeze().detach().numpy()

# 归一化处理结果，使其适合图像格式（0-255）
processed_image_normalized = ((processed_image - processed_image.min()) / 
                              (processed_image.max() - processed_image.min()) * 255).astype(np.uint8)

# 保存处理后的图像
output_path = './0.png'
save_processed_image(processed_image_normalized, output_path)

print(f"Processed image saved to {output_path}")