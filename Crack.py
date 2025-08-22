"""
CFD dataset class implemented for pytorch
Download the dataset from: https://drive.google.com/open?id=1y9SxmmFVh0xdQR-wdchUmnScuWMJ5_O-
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import random
import logging
import numpy as np
import cv2 
import torch
from os import path
from PIL import Image
from PIL import ImageEnhance
import torchvision.transforms as TT
from torch.utils.data import Dataset
from torch.utils.data import Subset
from torchvision.transforms import functional as TF
from torchvision.datasets.utils import list_files
import torchvision.transforms as transforms

class Crack(Dataset):
    """
    CamCrack810 dataset with augmentation and formatting
    """

    def __init__(self, data_root, split_mode):
        self.data_root = data_root#data文件
        self.split_mode = split_mode#是训练还是评估
        self.transforms = transforms
        self.num_return = 2

        self.logger = logging.getLogger('CamCrack810 Dataset')
        self.logger.debug('split_mode is set to %s', self.split_mode)#输出log


        if self.split_mode == 'train':
            train_data_root = path.join(self.data_root,  'train')
            self.dataset = CrackPILDataset(data_root=train_data_root)
        elif self.split_mode == 'valid':
            valid_data_root = path.join(self.data_root, 'val')
            self.dataset = CrackPILDataset(data_root=valid_data_root)
        elif self.split_mode == 'test':
            test_data_root = path.join(self.data_root, 'test')
            self.dataset = CrackPILDataset(data_root=test_data_root) 
        elif self.split_mode == 'pretrained':
            test_data_root = path.join(self.data_root, 'supervised')
            self.dataset = CrackPILDataset(data_root=test_data_root,mode = 1) 
        elif self.split_mode == 'prevalue':
            test_data_root = path.join(self.data_root, 'supervalid')
            self.dataset = CrackPILDataset(data_root=test_data_root,mode = 1) 
        else:
            self.logger.error('split_mode must be either "train" or "valid"')
            raise NotImplementedError

    def __getitem__(self, index):
        image, annot, bouad = self.dataset[index]
        # todo
        if self.split_mode == 'train':
            if random.random() > 0.5:
                image = TF.hflip(image)
                annot = TF.hflip(annot)
                bouad = TF.hflip(bouad)

            if random.random() > 0.5:
                image = TF.vflip(image)
                annot = TF.vflip(annot)
                bouad = TF.vflip(bouad)

            if random.random() > 0.5:
                image = TF.rotate(image, 90)
                annot = TF.rotate(annot, 90)
                bouad = TF.rotate(bouad, 90)
        # todo
        image=TF.to_tensor(image)
        annot=TF.to_tensor(annot)
        bouad=TF.to_tensor(bouad)
        # print(torch.max(image),torch.max(annot))
        return image, bouad, annot

    def __len__(self):
        return len(self.dataset)

    

class CrackPILDataset(Dataset):#原始PIL图像的CFD数据集

    def __init__(self, data_root,mode = 0):
        self.data_root = path.expanduser(data_root)
        self._image_dir = path.join(self.data_root, 'image')#导入对应的路径###注意改回去
        self._annot_dir = path.join(self.data_root, 'label')
        self._bouad_dir = path.join(self.data_root, 'boundary')
        self._image_paths = sorted(list_files(self._image_dir,suffix=('.png', '.PNG', '.jpg', '.JPG'),prefix=True))
        self._annot_paths = sorted(list_files(self._annot_dir,suffix=('.png', '.PNG', '.jpg', '.JPG'),prefix=True))
        self._bouad_paths = sorted(list_files(self._bouad_dir,suffix=('.png', '.PNG', '.jpg', '.JPG'),prefix=True))
        self.mode = mode
        assert len(self._image_paths) == len(
            self._annot_paths), 'Crack dataset corrupted'#断言触发，防止数目不对等

    def __getitem__(self, index):#打开图片
        if self.mode == 0:
            image = Image.open(self._image_paths[index]).convert('RGB')
            annot = Image.open(self._annot_paths[index], mode='r').convert('L')
            bouad = Image.open(self._bouad_paths[index], mode='r').convert('L')
            # image=np.array(image)
            # image=image/255
            # annot=np.array(annot)
            # annot=annot/255
            return image, annot ,bouad

    def __len__(self):
        return len(self._image_paths)

if __name__ == '__main__':
    leaveout_ids = [idx for idx in range(8)]
    Crack_dataset = Crack('../Datasets/', 'valid', leaveout_ids,transforms=None, download=False, extract=False)
#    import matplotlib.pyplot as plt
#    import torch
#    plt.ion()
#    for i in range(len(CFD_dataset)):
#        plt.imshow(torch.squeeze(CFD_dataset[i][1]).numpy())
#        plt.pause(0.1)
#    plt.show()
