import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp
import numpy as np
def confusion_matrix(x, y, n, ignore_label=None, mask=None):
    if mask is None:
        mask = np.ones_like(x) == 1
    k = (x >= 0) & (y < n) & (x != ignore_label) & (mask.astype(np.bool_))
    return np.bincount(n * x[k].astype(int) + y[k], minlength=n**2).reshape(n, n)

def getScores(conf_matrix):
    if conf_matrix.sum() == 0:
        return 0, 0, 0, 0, 0
    with np.errstate(divide='ignore',invalid='ignore'):
        globalacc = np.diag(conf_matrix).sum() / np.complex128(conf_matrix.sum()) # globalacc = np.diag(conf_matrix).sum() / np.cfloat(conf_matrix.sum())
        classpre = np.diag(conf_matrix) / conf_matrix.sum(0).astype(np.complex128)
        classrecall = np.diag(conf_matrix) / conf_matrix.sum(1).astype(np.complex128)
        IU = np.diag(conf_matrix) / (conf_matrix.sum(1) + conf_matrix.sum(0) - np.diag(conf_matrix)).astype(np.complex128)
        pre = classpre[1]
        recall = classrecall[1]
        iou = IU[1]
        aiu=(IU[1]+IU[0])/2
        F_score = 2*(recall*pre)/(recall+pre)
    return globalacc, pre, recall, F_score, iou, aiu