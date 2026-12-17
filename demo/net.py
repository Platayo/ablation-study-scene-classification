"""Network definition copied from the training code (common.py)."""
import os, json, math, time, random

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

NUM_CLASSES = 100

class Block(nn.Module):

    def __init__(self, cin, cout, stride, residual):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.residual = residual
        self.shortcut = None
        if residual and (stride != 1 or cin != cout):
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + (x if self.shortcut is None else self.shortcut(x))
        return F.relu(out)

class ProposalNet(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES, residual=True, layers=(2, 2, 2, 2), width=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        blocks, cin = ([], width)
        for stage, n in enumerate(layers):
            cout = width * 2 ** stage
            for b in range(n):
                blocks.append(Block(cin, cout, 2 if b == 0 and stage > 0 else 1, residual))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))

BLOCKS = {'18': (2, 2, 2, 2), '34': (3, 4, 6, 3)}

def build_net(arch='resnet18', init='kaiming', num_classes=NUM_CLASSES):
    """arch: resnet18, plain18, resnet34, plain34 (proposal network), or the same names with
    'course_' in front for the network from the course notebook."""
    if arch.startswith('course_'):
        return build_course_net(arch[len('course_'):], init, num_classes)
    net = ProposalNet(num_classes, residual=arch.startswith('resnet'), layers=BLOCKS[arch[-2:]])
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            if init == 'xavier':
                nn.init.xavier_uniform_(m.weight)
            else:
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    return net

class Residual(nn.Module):

    def __init__(self, input_channels, num_channels, use_1x1conv=False, strides=1, residual=True):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, num_channels, kernel_size=3, padding=1, stride=strides)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(input_channels, num_channels, kernel_size=1, stride=strides) if use_1x1conv and residual else None
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.bn2 = nn.BatchNorm2d(num_channels)
        self.residual = residual

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.residual:
            if self.conv3 is not None:
                X = self.conv3(X)
            Y = Y + X
        return F.relu(Y)

def resnet_block(input_channels, num_channels, num_residuals, first_block=False, residual=True):
    blk = []
    for i in range(num_residuals):
        if i == 0 and (not first_block):
            blk.append(Residual(input_channels, num_channels, use_1x1conv=True, strides=2, residual=residual))
        else:
            blk.append(Residual(num_channels, num_channels, residual=residual))
    return blk

def build_course_net(arch='resnet18', init='xavier', num_classes=NUM_CLASSES):
    residual = arch.startswith('resnet')
    n = BLOCKS[arch[-2:]]
    b1 = nn.Sequential(nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
    b2 = nn.Sequential(*resnet_block(64, 64, n[0], first_block=True, residual=residual))
    b3 = nn.Sequential(*resnet_block(64, 128, n[1], residual=residual))
    b4 = nn.Sequential(*resnet_block(128, 256, n[2], residual=residual))
    b5 = nn.Sequential(*resnet_block(256, 512, n[3], residual=residual))
    net = nn.Sequential(b1, b2, b3, b4, b5, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(512, num_classes))
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if init == 'xavier':
                nn.init.xavier_uniform_(m.weight)
            else:
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    return net
