# -*- coding: utf-8 -*-
"""
-------------------------------------------------
Project Name: unet
File Name: test.py
Author: chenming
Create Date: 2022/2/7
Description：
-------------------------------------------------
"""
import os
import logging
import time
import torch.nn as nn
from PIL import Image
from matplotlib import pyplot as plt
# from pytorch_grad_cam import GradCAM
# from pytorch_grad_cam.utils.image import show_cam_on_image
# from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget
from torch.nn import Conv2d
from torch.utils.tensorboard import SummaryWriter
from torchvision.models.segmentation import deeplabv3_resnet50, fcn_resnet50, lraspp_mobilenet_v3_large
from tqdm import tqdm
#from model.transformer_seg import SETRModel
from thop import profile
#from setr.SETR import SETR_PUP
from check.average_meter import AverageMeter
# from check.calculate_metrics import calculate_metrics
#from model.enet import ENet, ENet_improved, ENet_crop2
# from utils.utils_metrics import compute_mIoU, show_results
import glob
import numpy as np
import torch
import os
#from model.Models import AttU_Net, AttU_Net_min,R2AttU_Net, R2U_Net
import cv2
#from model.unet_model import UNet
#from model.FCN import FCN32s
#from model.ESCNet_min import ESCNet_min
#from model.DeepCrack import DeepCrack
from model.unet_ATT import *
from Crack_save import *

def test(data_path):
    isbi_dataset = Crack(data_path,'test')
    test_loader = torch.utils.data.DataLoader(
        isbi_dataset,
        batch_size=1, shuffle=False,
        num_workers=4, pin_memory=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # net=Deeplabv3plus_res101(num_classes=2)
    # net= BiSeNet(2, backbone='resnet18')
    net= UNet(3,1,base_c = 32).to(device)# middle
    net.load_state_dict(torch.load('/root/Ablation_weight/line5_Cam.pth', map_location=device)) # todo
    net.eval()
    print("Load model done.")
    with torch.no_grad():
        i=0
        for img, lab, name in test_loader:
            name = name[0]
            lab=lab.type(torch.LongTensor)
            img=img.type(torch.FloatTensor)
            img, lab = img.to(device), lab.to(device)
            pred,_=net(img)
            # print(pred.shape)                  #PSPNet特有的
            gt=lab.cpu().numpy()
            pred = pred.data.cpu().numpy()
            pred = (pred >= 0.5).astype(np.int32)
            pred = pred.squeeze(0).squeeze(0)
            pred[pred >= 0.5] = 255
            pred[pred < 0.5] = 0
            targets=lab.cpu().numpy()
            targets=targets*255
            targets=targets.squeeze(0)
            targets=targets.astype(np.uint8)
            pred=pred.astype(np.uint8)
            preds=Image.fromarray(pred,'L')
            targets=targets.squeeze(0)
            targets=Image.fromarray(targets,'L')
            npath=f"{data_path+'/Ablation_line5_Cam'}/{str(name)}.png"
            preds.save(npath)
            # npath=f"{data_path+'/gt/'}/{i}.png"
            # targets.save(npath)
            i+=1

if __name__ == "__main__":
    data_path='/root/ROS-main-bam/CamCrack789'
    test(data_path)
