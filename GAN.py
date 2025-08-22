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
    
    parser.add_argument('--data_root', default='ROS-main-bam/Deepcrack', help='data path')
    parser.add_argument('--savepath', default='log/', help='save path')

    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='initial learning rate')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--n_workers', type=int, default=4, help='number of threads in dataloader')
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--n_epochs', type=int, default=200, help='number of epochs to train')
    parser.add_argument('--n_steps', type=int, default=5, help='number of epochs to update learning rate')
    parser.add_argument('--resume_model', type=str, default=None)
    parser.add_argument('--print_freq', type=int, default=40, help='the frequency of printing losses (iterations)')
    parser.add_argument('--save_freq', type=int, default=1, help='the frequency of saving models (epochs)')

    return parser.parse_args()

def lr_poly(base_lr, iter, max_iter, power):
    return base_lr*((1-float(iter)/max_iter)**(power))

def adjust_learning_rate_D(optimizer, i_iter):
    lr = lr_poly(1e-4, i_iter, 800, 0.9)
    optimizer.param_groups[0]['lr'] = lr
    if len(optimizer.param_groups) > 1 :
        optimizer.param_groups[1]['lr'] = lr * 10
def one_hot(label, num_classes):
        label = label.cpu().numpy()
        one_hot = np.zeros((label.shape[0], num_classes, label.shape[1], label.shape[2]), dtype=label.dtype)
        for i in range(num_classes):
            one_hot[:,i,...] = (label==i)
        #handle ignore labels
        # return torch.FloatTensor(one_hot)
        return torch.tensor(one_hot)

def make_D_label(label, ignore_mask,cfg):
    ignore_mask = np.expand_dims(ignore_mask, axis=1)
    D_label = np.ones(ignore_mask.shape)*label
    D_label[ignore_mask] = 255
    D_label = Variable(torch.FloatTensor(D_label)).to(cfg.device)

    return D_label

def train(cfg):
    # 获取当前时间的时间戳
    timestamp = time.time()

    # 将时间戳转换为本地时间
    local_time = time.localtime(timestamp)
    print(local_time)
    # 格式化时间
    formatted_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
    formatted_time = time.strftime("%m%d%H", local_time)
    from model.discriminator import Con_Discriminator
    model_D = Con_Discriminator(num_classes=1).to(cfg.device)
    # 定义目标文件夹路径
    target_folder = os.path.join("./weight", formatted_time)
    target_folder +='_gan'
    # 检查文件夹是否存在，如果不存在则创建
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)
        print(f"Folder '{target_folder}' created successfully.")
    else:
        if os.listdir(target_folder):  # Check if the folder is not empty
            # Rename the folder to target_folder_1
            target_folder = target_folder + "_1"
            os.makedirs(target_folder)
            print(f"Folder '{target_folder}' created successfully.")
        else:
            # If the folder is empty, do nothing
            print(f"Folder '{target_folder}' already exists and is empty.")
    cfg.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 输出时间
    print("当前开始时间:", formatted_time)
    from model.unet_ATT import UNet
    net= UNet(3,1,base_c = 32).to(cfg.device)#define_deepcrack(in_nc=3, num_classes=2, ngf=64, norm='batch').to(cfg.device) #middle
    net.train()
    net.load_state_dict(torch.load('autodl-tmp/weight/031823_student_0.7f+l/model99.pth', map_location=cfg.device))  # todo
    from model.unet_bou import UNet
    teacher = UNet(3,1,base_c = 32).to(cfg.device)
    teacher.load_state_dict(torch.load('best_model(1).pth', map_location=cfg.device))  # todo
    teacher.eval()
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
    optimizer_D = optim.Adam(model_D.parameters(), lr=1e-4, betas=(0.9,0.99))
    train_set = Crack(cfg.data_root,'train')
    val_set = Crack(cfg.data_root,'valid')
    F1Score_base=0
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=cfg.batch_size, shuffle=True,
        num_workers=4, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=1, shuffle=True,
        num_workers=4, pin_memory=True)
    eval = 5
    freeze_epoch = 0
    criterion = BceDiceLoss()
    bce_loss = BCEWithLogitsLoss2d()
    cri_distill = ChannelWiseDivergence()
    l1_loss = nn.L1Loss()
    for epoch in range(cfg.n_epochs):
        loss_epoch = []
        loss_D_epoch= []
        loss_seg = []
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
        interp = nn.Upsample(size=(320,320), mode='bilinear', align_corners=True)
        model_D.train()
        optimizer_D.zero_grad()
        adjust_learning_rate_D(optimizer_D, epoch)
        for img,bou,lab in train_loader:
            lab=lab.type(torch.LongTensor).float()
            img=img.type(torch.FloatTensor)
            bou=bou.type(torch.FloatTensor)
            img, bou,lab = img.to(cfg.device), bou.to(cfg.device),lab.to(cfg.device)
            
            lab=lab.permute(1,0,2,3)
            lab=lab.squeeze(0)
            tea_outputs, tea_out =teacher(img,bou)
            outputs, stu_out = net(img)
            loss_distill = cri_distill(stu_out, tea_out)*0.7 + cri_distill(outputs, tea_outputs)
            # loss_distill = cri_distill(stu_out, tea_out)*0.7            
            loss = 0.5*criterion(outputs,lab) + 1.5 * loss_distill
            loss_seg.append(loss.data.cpu())
            interp = nn.Upsample(size=(img.size(2), img.size(3)), mode='bilinear', align_corners=True)
            dis_G_real, dis_G_real_local, dis_G_real_feat = model_D(img, F.softmax(outputs, dim=1))
            G_fake_decision = interp(dis_G_real).cuda()
            real_ = torch.ones(G_fake_decision.size()).cuda()
            G_fake_loss = bce_loss(G_fake_decision, real_)
            # G_fake_local_loss
            G_fake_decision_local = interp(dis_G_real_local).cuda()
            real_local = torch.ones(G_fake_decision_local.size()).cuda()
            G_fake_local_loss = bce_loss(G_fake_decision_local, real_local)

            # D_loss:
            output_l_detach = outputs.detach()
            dis_G_fake, dis_G_fake_local, dis_G_fake_feat = model_D(img, F.softmax(output_l_detach, dim=1))
            D_fake_decision = interp(dis_G_fake).cuda() # (10, 3, 320, 320)
            fake_ = torch.zeros(D_fake_decision.size()).cuda()
            D_fake_loss = bce_loss(D_fake_decision, fake_)
            # D_fake_local_loss
            D_fake_decision_local = interp(dis_G_fake_local).cuda()
            fake_local = torch.zeros(D_fake_decision_local.size()).cuda()
            D_fake_local_loss = bce_loss(D_fake_decision_local, fake_local)

            labels_gt = lab
            D_gt_v = Variable(one_hot(labels_gt, num_classes=1)).cuda()#区别
            ignore_mask_gt = (labels_gt.cpu().numpy() == 255)
            dis_gt_real, dist_gt_real_local, dis_gt_real_feat = model_D(img, D_gt_v)
            D_real_decision = interp(dis_gt_real)  # (10, 3, 320, 320)
            real_ = torch.ones(D_real_decision.size()).cuda()
            D_real_loss = bce_loss(D_real_decision, real_)
            # D_real_local_loss
            D_real_decision_local = interp(dis_gt_real).cuda()  
            real_local = torch.ones(D_real_decision_local.size()).cuda()
            D_real_local_loss = bce_loss(D_real_decision_local, real_local)
            # D_loss = (D_real_loss + D_fake_loss) * 0.5
            # D_loss = (D_real_loss + D_real_local_loss + D_fake_loss + D_fake_local_loss) * 0.25
            D_loss = (D_real_loss + D_real_local_loss + D_fake_loss + D_fake_local_loss) * 0.4
            loss_sup_all = loss + 0.5*(G_fake_loss + G_fake_local_loss)# + gen_fm_loss
            curr_losses = {'loss_sup': loss_sup_all}
            curr_losses_D = {'loss_D': D_loss}
            outputs = {'sup_pred': outputs}
            supe_total_loss = loss_sup_all
            dis_loss = D_loss
            supe_total_loss = supe_total_loss.mean().cuda()
            supe_total_loss.backward()
            optimizer.step()

            dis_loss = dis_loss.mean().cuda()
            dis_loss.backward()
            optimizer_D.step()
            loss_epoch.append(loss_sup_all.data.cpu())
            loss_D_epoch.append(dis_loss.data.cpu())
            i+=1
            if i % cfg.print_freq == 0 and i!=0:
                print('### iteration %5d of loss %5f seg loss %5f di loss %5f epoch %5d'%
                      (i + 1,
                        float(np.array(loss_epoch).mean()),
                        float(np.array(loss_seg).mean()),
                        float(np.array(loss_D_epoch).mean()),
                        epoch))
                
        if (epoch+1)% eval==0:
            conf_mat =np.zeros((2,2),dtype=np.float32)# np.zeros((dataset.dataset.num_labels, dataset.dataset.num_labels), dtype=np.float)
            net.eval()
            for img,bou,lab in val_loader:
                lab=lab.type(torch.LongTensor)
                img=img.type(torch.FloatTensor)
                bou=bou.type(torch.FloatTensor)
                img, bou,lab = img.to(cfg.device), bou.to(cfg.device),lab.to(cfg.device)
                pred,_=net(img)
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
    

            
