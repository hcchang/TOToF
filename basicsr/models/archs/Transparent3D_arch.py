#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from basicsr.models.archs.backbone import build_backbone

import numpy as np


class _ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(_ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.sharedMLP = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False), nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = self.sharedMLP(self.avg_pool(x))
        maxout = self.sharedMLP(self.max_pool(x))
        return self.sigmoid(avgout + maxout)


class _SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(_SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avgout, maxout], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

def Conv2D(
        in_channels: int, out_channels: int,
        kernel_size: int, stride: int, padding: int,
        is_seperable: bool = False, has_relu: bool = False,):
    modules = OrderedDict()

    if is_seperable:
        modules['depthwise'] = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding,
            groups=in_channels, bias=False,
        )
        modules['pointwise'] = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, stride=1, padding=0, bias=True,
        )
    else:
        modules['conv'] = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding,
            bias=True,
        )
    if has_relu:
        modules['relu'] = nn.ReLU()

    return nn.Sequential(modules)

class DecoderBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()

        padding = kernel_size // 2
        self.conv0 = Conv2D(
            in_channels, out_channels, kernel_size=kernel_size, padding=padding,
            stride=1, is_seperable=True, has_relu=True,
        )
        self.conv1 = Conv2D(
            out_channels, out_channels, kernel_size=kernel_size, padding=padding,
            stride=1, is_seperable=True, has_relu=False,
        )

    def forward(self, x):
        inp = x
        x = self.conv0(x)
        x = self.conv1(x)
        return x


class _Decoder(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, BatchNorm=nn.BatchNorm2d, upsample = True):
        super(_Decoder, self).__init__()

        self.upsample = upsample
        self.decode_conv = DecoderBlock(
            in_channels, out_channels, kernel_size=3)
        self.upscale = nn.ConvTranspose2d(
            out_channels, out_channels, kernel_size=2, stride=2, padding=0)
        self.proj_conv = Conv2D(out_channels, out_channels, kernel_size=3,
                                stride=1, padding=1, is_seperable=True, has_relu=True)

    def forward(self, inputs):
        inp, skip = inputs

        x = self.decode_conv(inp)
        if self.upsample:
            x = self.upscale(x)
        y = self.proj_conv(skip)
        return x + y

        return x


class _regression_block(nn.Module):
    def __init__(self, kernel_size=3, padding = 1, BatchNorm=nn.BatchNorm2d, upsample = True):
        super(_regression_block, self).__init__()
        self.upsample = upsample
        self.conv = nn.Sequential(nn.Conv2d(2, 96, kernel_size, padding=padding, bias=False),
                                  BatchNorm(96, affine=True),
                                  nn.ReLU(),
                                  nn.Conv2d(96, 48, kernel_size,
                                            stride=1, padding=padding, bias=False),
                                  BatchNorm(48, affine=True),
                                  nn.ReLU(),
                                  nn.Conv2d(48, 16, kernel_size,
                                            stride=1, padding=padding, bias=False),
                                  BatchNorm(16, affine=True),
                                  nn.ReLU(),
                                  nn.Conv2d(16, 4, kernel_size,
                                            stride=1, padding=padding, bias=False),
                                  BatchNorm(4, affine=True),
                                  nn.ReLU(),
                                  nn.Conv2d(4, 1, kernel_size,
                                            stride=1, padding=padding, bias=False)
                                  )

    def forward(self, inputs):
        down_layer, up_layer = inputs
        if self.upsample:
            down_layer = F.interpolate(down_layer, scale_factor=2)
        x = torch.cat([down_layer, up_layer], dim=1)
        x = self.conv(x)

        return x


class Transparent3D(nn.Module):
    def __init__(self, backbone='resnet', decoder=True, regression_block=False):
        super(Transparent3D, self).__init__()
        if backbone == 'mobilenet':
            channel = [8, 16, 24, 32, 96, 320]
        elif backbone == 'resnet':
            channel = [16, 32, 64, 128, 256, 512]
        else:
            raise NotImplementedError

        self.backbone = build_backbone(backbone)
        self.decoder = decoder
        self.regression_block = regression_block

        self.spatial_att = _SpatialAttention()
        self.channel_att1 = _ChannelAttention(channel[0])
        self.channel_att2 = _ChannelAttention(channel[1])
        self.channel_att3 = _ChannelAttention(channel[2])
        self.channel_att4 = _ChannelAttention(channel[3])
        self.channel_att5 = _ChannelAttention(channel[4])
        self.channel_att6 = _ChannelAttention(channel[5])

        self.dec1 = _Decoder(
            in_channels=channel[1], out_channels=channel[0])
        self.dec2 = _Decoder(
            in_channels=channel[2], out_channels=channel[1])
        self.dec3 = _Decoder(
            in_channels=channel[3], out_channels=channel[2])
        self.dec4 = _Decoder(
            in_channels=channel[4], out_channels=channel[3])
        self.dec5 = _Decoder(
            in_channels=channel[5], out_channels=channel[4], upsample = False)

        self.reg1 = _regression_block()
        self.reg2 = _regression_block()
        self.reg3 = _regression_block()
        self.reg4 = _regression_block()
        self.reg5 = _regression_block(upsample = False)

        self.out0 = DecoderBlock(
            in_channels=channel[0], out_channels=channel[0], kernel_size=3)
        self.out1 = Conv2D(in_channels=channel[0], out_channels=1, kernel_size=3,
                           stride=1, padding=1, is_seperable=False, has_relu=False)
        self._initialize_weights()

    def forward(self, input):
        c1, c2, c3, c4, c5, c6 = self.backbone(input)
        # print(c1.shape)
        # print(c2.shape)
        # print(c3.shape)
        # print(c4.shape)
        # print(c5.shape)
        # print(c6.shape)

        # mask6 = self.spatial_att(c6)
        # c6 = c6 * mask6
        # mask5 = self.spatial_att(c5)
        # c5 = c5 * mask5
        # mask4 = self.spatial_att(c4)
        # c4 = c4 * mask4
        # mask3 = self.spatial_att(c3)
        # c3 = c3 * mask3
        # mask2 = self.spatial_att(c2)
        # c2 = c2 * mask2
        mask1 = self.spatial_att(c1)
        c1 = c1 * mask1

        c2 = c2 * F.interpolate(mask1, size=(c2.shape[2], c2.shape[3]))
        c3 = c3 * F.interpolate(mask1, size=(c3.shape[2], c3.shape[3]))
        c4 = c4 * F.interpolate(mask1, size=(c4.shape[2], c4.shape[3]))
        c5 = c5 * F.interpolate(mask1, size=(c5.shape[2], c5.shape[3]))
        c6 = c6 * F.interpolate(mask1, size=(c6.shape[2], c6.shape[3]))

        if self.decoder:
            if self.regression_block:
                c6 = self.channel_att6(c6) * c6
                c6 = torch.sum(c6, dim=1, keepdim=True)

                c5 = self.channel_att5(c5) * c5
                c5 = torch.sum(c5, dim=1, keepdim=True)
                c5 = self.reg5((c6, c5))

                c4 = self.channel_att4(c4) * c4
                c4 = torch.sum(c4, dim=1, keepdim=True)
                c4 = self.reg4((c5, c4))

                c3 = self.channel_att3(c3) * c3
                c3 = torch.sum(c3, dim=1, keepdim=True)
                c3 = self.reg3((c4, c3))

                c2 = self.channel_att2(c2) * c2
                c2 = torch.sum(c2, dim=1, keepdim=True)
                c2 = self.reg2((c3, c2))

                c1 = self.channel_att1(c1) * c1
                c1 = torch.sum(c1, dim=1, keepdim=True)
                c1 = self.reg1((c2, c1))
            else:
                c6 = self.channel_att6(c6) * c6

                c5 = self.channel_att5(c5) * c5
                c5 = self.dec5((c6, c5))

                c4 = self.channel_att4(c4) * c4
                c4 = self.dec4((c5, c4))

                c3 = self.channel_att3(c3) * c3
                c3 = self.dec3((c4, c3))

                c2 = self.channel_att2(c2) * c2
                c2 = self.dec2((c3, c2))

                c1 = self.channel_att1(c1) * c1
                c1 = self.dec1((c2, c1))

                c1 = self.out0(c1)
                c1 = self.out1(c1)

        else:
            c6 = self.channel_att6(c6) * c6
            c6 = torch.sum(c6, dim=1, keepdim=True)

            c5 = self.channel_att5(c5) * c5
            c5 = torch.sum(c5, dim=1, keepdim=True)
            c5 = c5 + c6

            c4 = self.channel_att4(c4) * c4
            c4 = torch.sum(c4, dim=1, keepdim=True)
            c4 = c4 + F.interpolate(c5, scale_factor=2)

            c3 = self.channel_att3(c3) * c3
            c3 = torch.sum(c3, dim=1, keepdim=True)
            c3 = c3 + F.interpolate(c4, scale_factor=2)

            c2 = self.channel_att2(c2) * c2
            c2 = torch.sum(c2, dim=1, keepdim=True)
            c2 = c2 + F.interpolate(c3, scale_factor=2)

            c1 = self.channel_att1(c1) * c1
            c1 = torch.sum(c1, dim=1, keepdim=True)
            c1 = c1 + F.interpolate(c2, scale_factor=2)

        c1 = torch.mean(c1, dim=1, keepdim=True)
        c2 = torch.mean(c2, dim=1, keepdim=True)
        c3 = torch.mean(c3, dim=1, keepdim=True)
        c4 = torch.mean(c4, dim=1, keepdim=True)
        c5 = torch.mean(c5, dim=1, keepdim=True)

        return [c1, c3, mask1]

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
                if not m.bias is None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
