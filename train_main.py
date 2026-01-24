import torch
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data
import torchvision.utils as vutils
import torch.nn.functional as F
from torch.utils import data
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as dset
import torch.backends.cudnn as cudnn
import argparse
import random
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
import time
import cv2
import scipy.io as sio
import logging
from pathlib import Path
from torch.optim.lr_scheduler import StepLR

from hpf import *
from ResUNet1DB import UNet
from xunet import XuNet
from yednet import YedNet
from srnet import SRNet

TS_PARA = 60
PAYLOAD = 0.4
import math
PI = math.pi

import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1, 2, 3'


def myParseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', help='bows|bossbase|szu', default='szu')
    parser.add_argument('--dataroot', help='path to dataset', default='/home/libohong/Data/SZU-cover-resample-256-QF75-DCT')
    parser.add_argument('--workers', type=int, help='number of data loading workers', default=4)
    parser.add_argument('--batchSize', type=int, default=24, help='input batch size')
    parser.add_argument('--imageSize', type=int, default=256, help='the height / width of the input image to network')

    parser.add_argument('--niter', type=int, default=72, help='number of epochs to train for')
    parser.add_argument('--lrG', type=float, default=0.0001, help='learning rate, default=0.0002')
    parser.add_argument('--lrD', type=float, default=0.0001, help='learning rate, default=0.0002')

    parser.add_argument('--beta1', type=float, default=0.5, help='beta1 for adam. default=0.5')
    parser.add_argument('--netG', default='', help="path to netG (to continue training)")
    parser.add_argument('--netXu', default='', help="path to netXu (to continue training)")
    parser.add_argument('--netYed', default='', help="path to netYed (to continue training)")
    parser.add_argument('--netSR', default='', help="path to netSR (to continue training)")
    parser.add_argument('--outf', default='ce22_3true', help='folder to output images and model checkpoints')

    parser.add_argument('--config', default='', help='config for training')
    parser.add_argument('--manualSeed', type=int, help='manual seed')

    opt = parser.parse_args()
    return opt


class SZUDataset256(data.Dataset):
    def __init__(self, root, transforms=None):
        imgs = os.listdir(root)
        self.imgs = [os.path.join(root, img) for img in imgs]

        img2s = os.listdir("/home/libohong/Data/SZU-cover-resample-256_SI")
        self.img2s = [os.path.join("/home/libohong/Data/SZU-cover-resample-256_SI", img2) for img2 in img2s]

        self.transforms = transforms

    def __getitem__(self, index):
        img_path = self.imgs[index]
        img2_path = self.img2s[index]

        label = np.array([0, 1], dtype='int32')

        # data = cv2.imread(img_path, -1)
        P = sio.loadmat(img_path)
        data = P["dct_matrix"]
        bpnzAC = P["bpnzAC"]

        E = sio.loadmat(img2_path)
        e = E["est_e"]

        rand_ud = np.random.rand(256, 256)
        sample = {'data': data, 'rand_ud': rand_ud, 'label': label, 'bpnzAC': bpnzAC, 'e': e}
        if self.transforms:
            sample = self.transforms(sample)

        return sample

    def __len__(self):
        return len(self.imgs)


class ToTensor():
    def __call__(self, sample):
        data, rand_ud, label, bpnzAC, e = sample['data'], sample['rand_ud'], sample['label'], sample['bpnzAC'], sample['e'],

        data = np.expand_dims(data, axis=0)
        data = data.astype(np.float32)
        rand_ud = rand_ud.astype(np.float32)
        rand_ud = np.expand_dims(rand_ud, axis=0)
        # bpnzAC = np.expand_dims(bpnzAC, axis=0)
        bpnzAC = bpnzAC.astype(np.float32)
        e = np.expand_dims(e, axis=0)
        e = e.astype(np.float32)

        # data = data / 255.0

        new_sample = {
            'data': torch.from_numpy(data),
            'rand_ud': torch.from_numpy(rand_ud),
            'label': torch.from_numpy(label).long(),
            'bpnzAC': torch.from_numpy(bpnzAC),
            'e': torch.from_numpy(e),
        }

        return new_sample


class Dataset256(data.Dataset):
    def __init__(self, image_dir, transforms=None):
        self.image_dir = image_dir

        # self.prob_dir = prob_dir
        # self.dct_dir = dct_dir
        self.transforms = transforms
        self.postfix = 'resample-256-jpeg-75'
        self.steganography = 'bet-hill-uint8'

    def __getitem__(self, index):
        # img_path = '{}-cover-resample-256/{}.pgm'.format(self.image_dir, str(index + 1))
        dct_mat_path = '{}-cover-dct-{}/{}.mat'.format(self.image_dir, self.postfix, str(index + 1))
        hill_mat_path = '{}-hill-cp-uint8-{}/{}.mat'.format(self.image_dir, self.postfix, str(index + 1))
        # bet_hill_mat_path = '{}-{}-0.4-pro-map-{}/{}.mat'.format(self.image_dir, self.steganography, self.postfix, str(index + 1))

        # label = np.array([0, 1], dtype='int32')
        #
        # data = cv2.imread(img_path ,-1)#0-255
        dct_mat = sio.loadmat(dct_mat_path)
        dct = dct_mat['C_COEFFS']  # -1024-1023
        nzac = dct_mat['nzAC']

        hill_mat = sio.loadmat(hill_mat_path)
        hill_cp = hill_mat['hill_cp']

        # prob_mat = sio.loadmat(bet_hill_mat_path)
        # prob = prob_mat['prob_map']#0-0.6

        rand_ud = np.random.rand(256, 256)
        label = np.array([0, 1], dtype='int32')

        sample = {'dct': dct, 'nzac': nzac, 'hill_cp': hill_cp, 'rand_ud': rand_ud, 'label': label}

        if self.transforms:
            sample = self.transforms(sample)

        return sample

    def __len__(self):
        return 40000


class ToTensor256():
    def __call__(self, sample):
        dct, nzac, hill_cp, rand_ud, label = sample['dct'], sample['nzac'], sample['hill_cp'], sample['rand_ud'], \
        sample['label']

        dct = np.expand_dims(dct, axis=0)
        dct = dct.astype(np.float32)

        nzac = nzac.astype(np.float32)

        hill_cp = np.expand_dims(hill_cp, axis=0)
        hill_cp = hill_cp.astype(np.float32)

        rand_ud = rand_ud.astype(np.float32)
        rand_ud = np.expand_dims(rand_ud, axis=0)

        # prob = np.expand_dims(prob, axis=0)
        # prob = prob.astype(np.float32)

        # data = data / 255.0

        new_sample = {
            'dct': torch.from_numpy(dct),
            'nzac': torch.from_numpy(nzac),
            'hill_cp': torch.from_numpy(hill_cp),
            # 'prob': torch.from_numpy(prob),
            'rand_ud': torch.from_numpy(rand_ud),
            'label': torch.from_numpy(label).long(),

        }

        return new_sample


# custom weights initialization called on netG and netD
def weights_init_g(net):
    for m in net.modules():
        if isinstance(m,nn.Conv2d) and m.weight.requires_grad:
            m.weight.data.normal_(0., 0.02)
        elif isinstance(m, nn.ConvTranspose2d):
            m.weight.data.normal_(0., 0.02)
        elif isinstance(m, nn.Linear):
            m.weight.data.normal_(0., 0.02)
            m.bias.data.fill_(0)
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.normal_(1.0, 0.02)
            m.bias.data.fill_(0)

def weights_init_d(net):
    for m in net.modules():
        if isinstance(m,nn.Conv2d) and m.weight.requires_grad:
            m.weight.data.normal_(0., 0.01)
        elif isinstance(m, nn.ConvTranspose2d):
            m.weight.data.normal_(0., 0.01)
        elif isinstance(m, nn.Linear):
            m.weight.data.normal_(0., 0.02)
            m.bias.data.fill_(0)
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.normal_(1.0, 0.02)
            m.bias.data.fill_(0)


def weights_init_xunet(module):
  if type(module) == nn.Conv2d:
    if module.weight.requires_grad:
      nn.init.normal_(module.weight.data, mean=0, std=0.01)

      # nn.init.kaiming_normal_(module.weight.data, mode='fan_in', nonlinearity='relu')
      # nn.init.xavier_uniform_(module.weight.data)
      # nn.init.constant_(module.bias.data, val=0.2)
    # else:
    #   module.weight.requires_grad = True

  if type(module) == nn.Linear:
    nn.init.xavier_uniform_(module.weight.data)
    # nn.init.normal_(module.weight.data, mean=0, std=0.01)
    nn.init.constant_(module.bias.data, val=0)


def setLogger(log_path, mode='a'):
  logger = logging.getLogger()
  logger.setLevel(logging.INFO)

  if not logger.handlers:
    # Logging to a file
    file_handler = logging.FileHandler(log_path, mode=mode)
    file_handler.setFormatter(logging.Formatter('%(asctime)s: %(message)s', '%Y-%m-%d %H:%M:%S'))
    logger.addHandler(file_handler)

    # Logging to console
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(stream_handler)


class AverageMeter(object):
  def __init__(self):
    self.reset()

  def reset(self):
    self.val = 0
    self.avg = 0
    self.sum = 0
    self.count = 0

  def update(self, val, n=1):
    self.val = val
    self.sum += val * n
    self.count += n
    self.avg = self.sum / self.count


def loss_plot(hist, path = 'Train_hist.png', model_name = ''):
    x = range(len(hist['D_loss_Xu']))

    y1 = hist['D_loss_Xu']
    y2 = hist['G_loss']
    y3 = hist['D_loss_Yed']
    y4 = hist['D_loss_SR']


    plt.plot(x, y1, label='D_loss_Xu')
    plt.plot(x, y2, label='G_loss')
    plt.plot(x, y3, label='D_loss_Yed')
    plt.plot(x, y4, label='D_loss_SR')

    plt.xlabel('Iter')
    plt.ylabel('Loss')

    plt.legend(loc=4)
    plt.grid(True)
    plt.tight_layout()

    path = os.path.join(path, model_name + '_loss.png')

    plt.savefig(path)

    plt.close()


def main():
    opt = myParseArgs()
    try:
        os.makedirs(opt.outf)
    except OSError:
        pass

    opt.manualSeed = 1179
    if opt.manualSeed is None:
        opt.manualSeed = random.randint(1, 10000)
    print("Random Seed: ", opt.manualSeed)
    random.seed(opt.manualSeed)
    torch.manual_seed(opt.manualSeed)

    cudnn.benchmark = True
    LOG_PATH = os.path.join(opt.outf, 'model_log_' + opt.config)
    setLogger(LOG_PATH, mode='w')

    transform = transforms.Compose([ToTensor(), ])
    dataset = SZUDataset256(opt.dataroot, transforms=transform)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=opt.batchSize,
                                             shuffle=True, num_workers=int(opt.workers), drop_last=True)

    netG = UNet()
    netG = nn.DataParallel(netG)
    netG = netG.cuda()
    netG.apply(weights_init_g)

    ############### Add texture reward ###############
    # hpf = HPF_LAP2()
    # hpf = nn.DataParallel(hpf)
    # hpf = hpf.cuda()
    ############### Add texture reward ###############

    if opt.netG != '':
        logging.info('-' * 8)
        logging.info('Load state_dict in {}'.format(opt.netG))
        logging.info('-' * 8)
        netG.load_state_dict(torch.load(opt.netG))
    # print(netG)

    netXu = XuNet()
    netXu = nn.DataParallel(netXu)
    netXu = netXu.cuda()
    netXu.apply(weights_init_xunet)

    if opt.netXu != '':
        logging.info('-' * 8)
        logging.info('Load state_dict in {}'.format(opt.netXu))
        logging.info('-' * 8)
        netXu.load_state_dict(torch.load(opt.netXu))
    # print(netXu)

    netYed = YedNet()
    netYed = nn.DataParallel(netYed)
    netYed = netYed.cuda()
    netYed.apply(weights_init_d)

    if opt.netYed != '':
        logging.info('-' * 8)
        logging.info('Load state_dict in {}'.format(opt.netYed))
        logging.info('-' * 8)
        netYed.load_state_dict(torch.load(opt.netYed))
    # print(netYed)

    netSR = SRNet()
    netSR = nn.DataParallel(netSR)
    netSR = netSR.cuda()
    netSR.apply(weights_init_d)

    if opt.netSR != '':
        logging.info('-' * 8)
        logging.info('Load state_dict in {}'.format(opt.netSR))
        logging.info('-' * 8)
        netSR.load_state_dict(torch.load(opt.netSR))
    # print(netSR)

    criterion = nn.CrossEntropyLoss().cuda()

    # real_label = 0
    # fake_label = 1
    # setup optimizer
    optimizerD1 = optim.Adam(netXu.parameters(), lr=opt.lrD, betas=(opt.beta1, 0.999))
    optimizerD2 = optim.Adam(netYed.parameters(), lr=opt.lrD, betas=(opt.beta1, 0.999))
    optimizerD3 = optim.Adam(netSR.parameters(), lr=opt.lrD, betas=(opt.beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=opt.lrG, betas=(opt.beta1, 0.999))

    scheduler_D1 = StepLR(optimizerD1, step_size=20, gamma=0.4)
    scheduler_D2 = StepLR(optimizerD2, step_size=20, gamma=0.4)
    scheduler_D3 = StepLR(optimizerD3, step_size=20, gamma=0.4)
    scheduler_G = StepLR(optimizerG, step_size=20, gamma=0.4)

    iteration_xu = 0
    iteration_yed = 0
    iteration_sr = 0

    train_hist = {}
    train_hist['D_loss_Xu'] = []
    train_hist['D_loss_Yed'] = []
    train_hist['D_loss_SR'] = []
    train_hist['G_loss'] = []
    train_hist['per_epoch_time'] = []
    train_hist['total_time'] = []

    Q = sio.loadmat(r'/home/libohong/Data/quant.mat')
    quant = Q['quant']
    quant = torch.tensor(quant, dtype=torch.float32)
    quant = torch.unsqueeze(quant, 0)
    quant = torch.unsqueeze(quant, 0)
    #
    J = sio.loadmat(r'/home/libohong/Project/Auto/jt_hp7.mat')
    jt = J['rho']
    jt = torch.tensor(jt, dtype=torch.float32)
    jt = torch.unsqueeze(jt, 0)
    jt = torch.unsqueeze(jt, 0)


    IDCTBase = torch.zeros([64, 1, 8, 8], dtype=torch.float32)
    w = torch.ones([8], dtype=torch.float32)
    w[0] = 1.0 / math.sqrt(2.0)

    for i in range(0, 8):
        for j in range(0, 8):
            for k in range(0, 8):
                for l in range(0, 8):
                    IDCTBase[i * 8 + j, :, k, l] = w[k] * w[l] / 4.0 * math.cos(
                        PI / 16.0 * k * (2 * i + 1)) * math.cos(PI / 16.0 * l * (2 * j + 1))

    IDCTKernel = nn.Parameter(IDCTBase, requires_grad=False)

    quant = quant.cuda()
    IDCTKernel = IDCTKernel.cuda()
    jt = jt.cuda()


    start_time = time.time()
    for epoch in range(opt.niter):

        netG.train()
        netXu.train()
        netYed.train()
        netSR.train()

        scheduler_D1.step()
        scheduler_D2.step()
        scheduler_D3.step()
        scheduler_G.step()

        epoch_start_time = time.time()
        for i, sample in enumerate(dataloader, 0):

            # train with real
            optimizerG.zero_grad()

            data, rand_ud, label, bpnzAC, e = sample['data'], sample['rand_ud'], sample['label'], sample['bpnzAC'], sample['e']
            cover, n, label, bpnzAC, e = data.cuda(), rand_ud.cuda(), label.cuda(), bpnzAC.cuda(), e.cuda()

            coverD = torch.mul(quant, cover)
            coverD = nn.functional.conv2d(input=coverD, weight=IDCTKernel, stride=8) + 128
            coverD = F.pixel_shuffle(coverD, 8)

            p_p, p_m = netG(coverD)

            p_plus = p_p / 2.0 + 1e-5
            p_minus = p_m / 2.0 + 1e-5

            m = torch.zeros_like(cover)
            m[n < p_plus] = 1
            m[n > (torch.ones_like(cover) - p_minus)] = -1

            # ones_indices = torch.nonzero(m == 1)
            # num_ones_old = ones_indices.size(0)
            # print("old: ", num_ones_old)

            if epoch > 61:
                mask_rate = 0.1
                mask = (torch.rand_like(m.float()) > mask_rate).to(dtype=m.dtype)
                m = m * mask

            # ones_indices = torch.nonzero(m == 1)
            # num_ones = ones_indices.size(0)
            # print("new: ", num_ones)
            # print("new: ", float(num_ones) / float(num_ones_old))
            # import sys
            # sys.exit()


            stego = cover + m
            stego.requires_grad = True
            stego.retain_grad()


            stegoD = torch.mul(quant, stego)
            stegoD = nn.functional.conv2d(input=stegoD, weight=IDCTKernel, stride=8) + 128
            stegoD = F.pixel_shuffle(stegoD, 8)

            C = -(p_plus * torch.log2(p_plus) + p_minus * torch.log2(p_minus) + (
                        1 - p_plus - p_minus + 1e-5) * torch.log2(1 - p_plus - p_minus + 1e-5))

            d_input = torch.zeros(opt.batchSize * 2, 1, 256, 256).cuda()

            d_input[0:opt.batchSize * 2:2, :] = coverD
            d_input[1:opt.batchSize * 2:2, :] = stegoD

            ############### Add texture reward ###############


            # texture = hpf(coverD)
            # texture = abs(texture)
            # texture = torch.sum(texture, dim=0)


            ############### Add texture reward ###############

            label = label.reshape(-1)

            optimizerD1.zero_grad()
            errD1 = criterion(netXu(d_input), label)  # .detach()

            optimizerD2.zero_grad()
            errD2 = criterion(netYed(d_input), label)  # .detach()

            optimizerD3.zero_grad()
            errD3 = criterion(netSR(d_input), label)  # .detach()

            # 选最大的loss更新D，说明其能力更弱
            # 选最小的loss更新G，说明其能力更强
            err_list = [errD1, errD2, errD3]
            max_idx = err_list.index(max(err_list))
            min_idx = err_list.index(min(err_list))


            if min_idx == 0:
                errD1.backward(retain_graph=True)
                m_grad = stego.grad.data  # 用于更新G
                reward = 1e+7 * m * m_grad
                mask_plus = torch.where(m.eq(torch.ones_like(cover)),
                                        torch.ones_like(cover), torch.zeros_like(cover))
                mask_minus = torch.where(m.eq(-1 * torch.ones_like(cover)),
                                         torch.ones_like(cover), torch.zeros_like(cover))
                entropy = torch.log(p_plus) * mask_plus + torch.log(p_minus) * mask_minus
                # g_l1 = torch.mean(entropy * reward * texture)
                g_l1 = torch.mean(entropy * reward)
                iteration_xu += 1

            elif min_idx == 1:
                errD2.backward(retain_graph=True)
                m_grad = stego.grad.data  # 用于更新G
                reward = 1e+7 * m * m_grad
                mask_plus = torch.where(m.eq(torch.ones_like(cover)),
                                        torch.ones_like(cover), torch.zeros_like(cover))
                mask_minus = torch.where(m.eq(-1 * torch.ones_like(cover)),
                                         torch.ones_like(cover), torch.zeros_like(cover))
                entropy = torch.log(p_plus) * mask_plus + torch.log(p_minus) * mask_minus
                # g_l1 = torch.mean(entropy * reward * texture)
                g_l1 = torch.mean(entropy * reward)
                iteration_yed += 1

            else:
                errD3.backward(retain_graph=True)
                m_grad = stego.grad.data  # 用于更新G
                reward = 1e+7 * m * m_grad
                mask_plus = torch.where(m.eq(torch.ones_like(cover)),
                                        torch.ones_like(cover), torch.zeros_like(cover))
                mask_minus = torch.where(m.eq(-1 * torch.ones_like(cover)),
                                         torch.ones_like(cover), torch.zeros_like(cover))
                entropy = torch.log(p_plus) * mask_plus + torch.log(p_minus) * mask_minus
                # g_l1 = torch.mean(entropy * reward * texture)
                g_l1 = torch.mean(entropy * reward)
                iteration_sr += 1

            # g_l3 = torch.mean(jt * m * entropy)

            if max_idx == 0:
                errD1.backward()
                optimizerD1.step()
            elif max_idx == 1:
                errD2.backward()
                optimizerD2.step()
            else:
                errD3.backward()
                optimizerD3.step()

            # g_l2 = torch.mean((C.sum(dim=(1, 2, 3)) - 256 * 256 * PAYLOAD) ** 2)
            g_l2 = torch.mean((C.sum(dim=(1, 2, 3)) - torch.mean(bpnzAC) * PAYLOAD) ** 2)

            g_l4 = torch.mean(entropy)

            errG = -g_l1 + 1e-7 * g_l2 - 175 * g_l4
            if epoch > 0:
                train_hist['G_loss'].append(errG.item())
                train_hist['D_loss_Xu'].append(errD1.item())
                train_hist['D_loss_Yed'].append(errD2.item())
                train_hist['D_loss_SR'].append(errD3.item())

            errG.backward()
            optimizerG.step()

            logging.info('Epoch: [%d/%d][%d/%d] Loss_D1: %.4f Loss_D2: %.4f  Loss_D3: %.4f Loss_G: %.4f  C:%.4f' %
                         (epoch, opt.niter - 1, i, len(dataloader), errD1.item(), errD2.item(), errD3.item(),
                          errG.item(), C.sum().item() / opt.batchSize))

        train_hist['per_epoch_time'].append(time.time() - epoch_start_time)

        # do checkpointing
        # if (epoch + 1) % 10 == 2 and (epoch + 1) >= (opt.niter - 14):
        if (epoch + 1) % 10 == 2:
            torch.save(netG.state_dict(), '%s/spuv1_epoch_%s_%d.pth' % (opt.outf, opt.config, epoch + 1))

        logging.info(
            "xunet for %d iters, YedNet for %d iters, SRNet for %d iters" % (iteration_xu, iteration_yed, iteration_sr))
        loss_plot(train_hist, opt.outf, model_name=opt.outf + opt.config)

    train_hist['total_time'].append(time.time() - start_time)
    logging.info("Avg one epoch time: %.2f, total %d epochs time: %.2f" % (np.mean(train_hist['per_epoch_time']),
                                                                           epoch, train_hist['total_time'][0]))
    logging.info(
        "xunet for %d iters, YedNet for %d iters, SRNet for %d iters" % (iteration_xu, iteration_yed, iteration_sr))
    logging.info("Training finish!... save training results")


if __name__ == '__main__':
    main()