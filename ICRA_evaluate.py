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

from Crack import *
from tool import *
from check.calculate_metric import *
# from model.CT_crackseg.TransMUNet import TransMUNet
# from model.PP_liteseg import PPLiteSeg
def fps_params_flops(model, size):
    import time
    device = torch.device('cuda')
    model.eval()
    model.to(device)
    iterations = None
    
    input = torch.randn(size).to(device)
    with torch.no_grad():
        for _ in range(10):
            model(input)

        if iterations is None:
            elapsed_time = 0
            iterations = 100
            while elapsed_time < 1:
                torch.cuda.synchronize()
                torch.cuda.synchronize()
                t_start = time.time()
                for _ in range(iterations):
                    model(input)
                torch.cuda.synchronize()
                torch.cuda.synchronize()
                elapsed_time = time.time() - t_start
                iterations *= 2
            FPS = iterations / elapsed_time
            iterations = int(FPS * 6)

        print('=========Speed Testing=========')
        torch.cuda.synchronize()
        t_start = time.time()
        for _ in range(iterations):
            model(input)
        torch.cuda.synchronize()
        elapsed_time = time.time() - t_start
        latency = elapsed_time / iterations * 1000
    torch.cuda.empty_cache()
    FPS = 1000 / latency
    print(FPS, ">>>res. ", size)
def evaluate(data_path):
    isbi_dataset = Crack(data_path, 'test')
    test_loader = torch.utils.data.DataLoader(
        isbi_dataset,
        batch_size=1, shuffle=True,
        num_workers=4, pin_memory=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    from model.unet_ATT import UNet
    net = UNet(3, 1, base_c=32).to(device)  # middle
    
    # List of model paths to load
    model_paths = [
        'best_model.pth',
        'model49.pth',
        'model99.pth',
        'model149.pth',
        'model199.pth',
    ]
    base_path = '/root/autodl-tmp/weight/032718_gan_Cam_lastline/'
    for model_path in model_paths:
        # Load the model checkpoint
        net.load_state_dict(torch.load(base_path+model_path, map_location=device))
        net.eval()
        print(f"Load model {model_path} done.")
        
        conf_mat = np.zeros((2, 2), dtype=np.float32)
        with torch.no_grad():
            i = 0
            for img, bou,lab in test_loader:
                lab = lab.type(torch.LongTensor)
                img = img.type(torch.FloatTensor)
                img, lab = img.to(device), lab.to(device)
                pred,_ = net(img)
                gt = lab.cpu().numpy()
                pred = pred.data.cpu().numpy()
                pred = (pred >= 0.5).astype(np.int32)
                
                oriSize = (320, 320)
                pred = pred.squeeze(0)
                gt = gt.squeeze(0)
                conf_mat += confusion_matrix(gt, pred, 2)
                i += 1
            
            globalacc, pre, recall, F_score, iou, aiu = getScores(conf_mat)
            print(f'Model: {model_path}')
            print('Epoch 0 glob acc : {0:.6f}, pre : {1:.6f}, recall : {2:.6f}, F_score : {3:.6f}, IoU : {4:.6f}, AIU : {5:.6f}'.format(
                globalacc, pre, recall, F_score, iou, aiu))
            print('-' * 50)

if __name__ == "__main__":
    data_path = 'ROS-main-bam/CamCrack789'
    evaluate(data_path)