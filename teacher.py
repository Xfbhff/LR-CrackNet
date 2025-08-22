import time
import torchvision
import matplotlib.pyplot as plt
import pandas as pd
from check.calculate_metric import calculate_metrics
from Crack import *
from tool import *
import torch
from loss import * 
from torch import optim
import argparse
# from loss import *
import torch.nn as nn
from check import *
from torch.autograd import Variable
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader, random_split
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda:0')
    
    parser.add_argument('--data_root', default='./Deepcrack', help='data path')
    parser.add_argument('--savepath', default='log/', help='save path')

    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='initial learning rate')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--n_workers', type=int, default=4, help='number of threads in dataloader')
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--n_epochs', type=int, default=100, help='number of epochs to train')
    parser.add_argument('--n_steps', type=int, default=5, help='number of epochs to update learning rate')
    parser.add_argument('--resume_model', type=str, default=None)
    parser.add_argument('--print_freq', type=int, default=20, help='the frequency of printing losses (iterations)')
    parser.add_argument('--save_freq', type=int, default=1, help='the frequency of saving models (epochs)')

    return parser.parse_args()
def train(cfg):
    # 获取当前时间的时间戳
    timestamp = time.time()

    # 将时间戳转换为本地时间
    local_time = time.localtime(timestamp)
    print(local_time)
    # 格式化时间
    formatted_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
    formatted_time = time.strftime("%m%d%H", local_time)

    # 定义目标文件夹路径
    target_folder = os.path.join("./weight", formatted_time)

    # 检查文件夹是否存在，如果不存在则创建
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)
        print(f"Folder '{target_folder}' created successfully.")
    else:
        print(f"Folder '{target_folder}' already exists.")
    cfg.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 输出时间
    print("当前开始时间:", formatted_time)
    from model.unet_bou import UNet
    net= UNet(3,1,base_c = 32).to(cfg.device)#define_deepcrack(in_nc=3, num_classes=2, ngf=64, norm='batch').to(cfg.device) #middle
    net.train()
    net.load_state_dict(torch.load('/root/autodl-tmp/ROS-main-bam/weight/model49.pth', map_location=cfg.device),strict = False)  # todo
    # net.freeze_except_heads(freeze=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
    train_set = Crack(cfg.data_root,'train')
    val_set = Crack(cfg.data_root,'valid')
    # full_dataset = Crack(cfg.data_root, 'train')

    # # 计算训练集和验证集的大小
    # train_size = int(0.7 * len(full_dataset))
    # val_size = len(full_dataset) - train_size

    # # 随机划分数据集
    # train_set, val_set_ = random_split(full_dataset, [train_size, val_size])

    # 创建 DataLoader
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size, shuffle=True,
        num_workers=0, pin_memory=False
    )

    val_loader = DataLoader(
        val_set,
        batch_size=1, shuffle=True,
        num_workers=4, pin_memory=True
    )
    F1Score_base=0
    eval = 5
    freeze_epoch = 0
    criterion = BceDiceLoss()
    count = 0
    for epoch in range(cfg.n_epochs):
        loss_epoch = []
        for param_group in optimizer.param_groups:
            lr=cfg.lr*0.99**(epoch)
            # lr=cfg.lr*(1-(epoch/cfg.n_epochs)**2)
            param_group['lr'] = lr
        i=0
        print('lr=%f' % lr)
        # if epoch == freeze_epoch:
        #     net.freeze_except_heads(freeze=False)
        #     print('now all will be trained')
        net.train()

        for img,bou,lab in train_loader:
            lab=lab.type(torch.LongTensor).float()
            img=img.type(torch.FloatTensor)
            bou=bou.type(torch.FloatTensor)
            img, bou,lab = img.to(cfg.device), bou.to(cfg.device),lab.to(cfg.device)
            
            lab=lab.permute(1,0,2,3)
            lab=lab.squeeze(0)
        
            # loss = criterion(pred,lab)*100
            ###orgin,deep supervised###
            outputs =net(img,bou)
            lc1, lc2 = 0.3, 0.7

            # loss_ce = ce_loss(outputs, lab.long())

            # loss_dice = dice_loss(outputs, lab, softmax=True)

            loss = criterion(outputs,lab) # kd_loss(kd_encorder,kd_decorder,final_up)

            # loss = lc1 * loss_ce + lc2 * loss_dice + loss_kd    
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_epoch.append(loss.data.cpu())
            i+=1
            if i % cfg.print_freq == 0 and i!=0:
                print('### iteration %5d of loss %5f epoch %5d'%
                      (i + 1,
                        float(np.array(loss_epoch).mean()),epoch))
        if (epoch+1)% eval==0:
            conf_mat =np.zeros((2,2),dtype=np.float32)# np.zeros((dataset.dataset.num_labels, dataset.dataset.num_labels), dtype=np.float)
            net.eval()
            for img,bou,lab in val_loader:
                lab=lab.type(torch.LongTensor)
                img=img.type(torch.FloatTensor)
                bou=bou.type(torch.FloatTensor)
                img, bou,lab = img.to(cfg.device), bou.to(cfg.device),lab.to(cfg.device)
                pred=net(img,bou)
                lab=lab.permute(1,0,2,3)
                
                gt=lab.cpu().numpy()
                pred = pred.data.cpu().numpy()
                pred = (pred >= 0.5).astype(np.int32)
                
                gt=gt.squeeze(0)
                # gt = np.expand_dims(cv2.resize(np.squeeze(gt, axis=0), oriSize, interpolation=cv2.INTER_NEAREST), axis=0)
                ## pred = np.expand_dims(cv2.resize(np.squeeze(pred, axis=0), oriSize, interpolation=cv2.INTER_NEAREST), axis=0)
                pred = pred.squeeze(0)
                conf_mat += confusion_matrix(gt, pred, 2)
                i+=1
            _, _, _, F_score, _, _ = getScores(conf_mat)
            print(F_score)
            if F_score > F1Score_base:
                print(F1Score_base)
                F1Score_base=F_score
                formatted_f1score = "{:.5f}".format(F_score)
                torch.save(net.state_dict(), target_folder+'/best_model'+'.pth')
                print('saving the model at the end of epoch %d' % (epoch))
            if (epoch+1)%50==0:
                print(F1Score_base)
                formatted_f1score = "{:.5f}".format(F_score)
                torch.save(net.state_dict(), target_folder+'/model'+str(epoch)+'.pth')
                print('saving the model at the end of epoch %d' % (epoch))
    torch.save(net.state_dict(), target_folder+'/model_last'+'.pth')
    print(F1Score_base)
    print('saving the model at the end of epoch %d' % (epoch))
    # 获取当前时间的时间戳
    timestamp = time.time()

    # 将时间戳转换为本地时间
    local_time = time.localtime(timestamp)

    # 格式化时间
    formatted_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)

    # 输出时间
    print("当前结束时间:", formatted_time)
    # from evaluate import evaluate
    # evaluate(cfg.data_root)

if __name__ == "__main__":
    cfg=parse_args()
    train(cfg)
    

            
