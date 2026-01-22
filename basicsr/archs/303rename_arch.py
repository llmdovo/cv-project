from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import basicsr.archs.Upsamplers as Upsamplers
from basicsr.utils.registry import ARCH_REGISTRY


class DepthWiseConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1,
                 dilation=1, bias=True, padding_mode="zeros", with_norm=False, bn_kwargs=None):
        super(DepthWiseConv, self).__init__()

        self.dw = torch.nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_ch,
                bias=bias,
                padding_mode=padding_mode,
        )

        self.pw = torch.nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=(1, 1),
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=False,
        )

    def forward(self, input):
        out = self.dw(input)
        out = self.pw(out)
        return out


class BSConvU(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 dilation=1, bias=True, padding_mode="zeros", with_ln=False, bn_kwargs=None):
        super().__init__()
        self.with_ln = with_ln
        # check arguments
        if bn_kwargs is None:
            bn_kwargs = {}

        # pointwise
        self.pw=torch.nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(1, 1),
                stride=1,
                padding=0,
                dilation=1,
                groups=1,
                bias=False,
        )

        # depthwise
        self.dw = torch.nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=out_channels,
                bias=bias,
                padding_mode=padding_mode,
        )

    def forward(self, fea):
        fea = self.pw(fea)
        fea = self.dw(fea)
        return fea


class GSCM(nn.Module):
    def __init__(self, dim, growth_rate=2.0):
        super().__init__()
        hidden_dim = int(dim * growth_rate)

        self.expand = nn.Conv2d(dim, hidden_dim, 1)
        self.gate_conv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.fuse = nn.Conv2d(dim, dim, 1, bias=False)
        self.act = nn.GELU()
        self.sigmoid = nn.Sigmoid()
        self.scale = nn.Parameter(torch.tensor(1.0) * 1e-5)


    def forward(self, x):
        input = x
        x = self.act(self.expand(x))
        x1, x2 = x.chunk(2, dim=1)
        x1 = self.sigmoid(self.gate_conv(x1))
        x = self.fuse(((x2*self.scale) * x1))
        return x + input


class LRM(nn.Module):
    def __init__(self, dim, growth_rate=1.25):
        super().__init__()
        hidden_dim = int(dim * growth_rate)
        self.conv_0 = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1),
            nn.Conv2d(hidden_dim,hidden_dim,3,1,1,groups=hidden_dim)
        )
        self.act =nn.GELU()
        self.conv_1 = nn.Conv2d(hidden_dim, dim, 1, 1, 0)

    def forward(self, x):
        x = self.conv_0(x)
        x = self.act(x)
        x = self.conv_1(x)
        return x

class MSVGA(nn.Module):
    def __init__(self, in_channels=96, dim=48):
        super(MSVGA, self).__init__()
        self.linear_0 = nn.Conv2d(in_channels, dim*2, 1, ) #C:96->96
        self.linear_1 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.linear_2 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.linear_3 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.linear_4 = nn.Conv2d(dim, dim, 1, 1, 0)

        self.dw_conv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

        self.down_scale8 = 8
        self.down_scale5 = 5

        self.gelu = nn.GELU()

        self.alpha8 = nn.Parameter(torch.ones((1, dim, 1, 1)))
        self.belt8 = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.alpha5 = nn.Parameter(torch.ones((1, dim, 1, 1)))
        self.belt5 = nn.Parameter(torch.zeros((1, dim, 1, 1)))

        self.sigmoid = nn.Sigmoid()

        self.lde = LRM(dim)

    def forward(self, input):
        _,_,h,w = input.shape
        y, x = self.linear_0(input).chunk(2, dim=1)
        x_s = self.dw_conv(F.adaptive_max_pool2d(x, (h // self.down_scale8, w // self.down_scale8)))
        x_m = self.dw_conv(F.adaptive_max_pool2d(x, (h // self.down_scale5, w // self.down_scale5)))
        x_v = torch.var(x, dim=(-2,-1), keepdim=True)
        x_s1 = F.interpolate(self.gelu(self.linear_1(x_s * self.alpha8 + x_v * self.belt8)), size=(h, w),
                                mode='nearest')
        x_m1 = F.interpolate(self.gelu(self.linear_2(x_m * self.alpha5 + x_v * self.belt5)), size=(h, w),
                                 mode='nearest')
        x_1 = x * self.sigmoid(self.linear_3(x_s1 + x_m1))

        y_1 = self.lde(y)

        return self.linear_4(x_1+y_1)


class MSAB(nn.Module):
    def __init__(self, in_channels, out_channels, conv=nn.Conv2d, p=0.25):
        super(MSAB, self).__init__()
        kwargs = {'padding': 1}

        self.dc = self.distilled_channels = in_channels // 2
        self.rc = self.remaining_channels = in_channels

        self.c1_d = nn.Conv2d(in_channels, self.dc, 1)
        self.c1_r = conv(in_channels, self.rc, kernel_size=3,  **kwargs)
        self.c2_d = nn.Conv2d(self.remaining_channels, self.dc, 1)
        self.c2_r = conv(self.remaining_channels, self.rc, kernel_size=3, **kwargs)
        self.c3_d = nn.Conv2d(self.remaining_channels, self.dc, 1)
        self.c3_r = conv(self.remaining_channels, self.rc, kernel_size=3, **kwargs)

        self.c4 = conv(self.remaining_channels, self.dc, kernel_size=3, **kwargs)
        self.act = nn.GELU()

        self.eesa = MSVGA(self.dc*4)
        self.gate = GSCM(in_channels)

    def forward(self, input):

        distilled_c1 = self.act(self.c1_d(input))
        r_c1 = (self.c1_r(input))
        r_c1 = self.act(r_c1 + input)

        distilled_c2 = self.act(self.c2_d(r_c1))
        r_c2 = (self.c2_r(r_c1))
        r_c2 = self.act(r_c2 + r_c1)

        distilled_c3 = self.act(self.c3_d(r_c2))
        r_c3 = (self.c3_r(r_c2))
        r_c3 = self.act(r_c3 + r_c2)

        r_c4 = self.act(self.c4(r_c3))

        out = torch.cat([distilled_c1, distilled_c2, distilled_c3, r_c4], dim=1)
        out = self.eesa(out)
        out = self.gate(out)

        return out * 0.1 + input



@ARCH_REGISTRY.register()
class MSVANet(nn.Module):
    def __init__(self, num_in_ch=3, num_feat=48, num_block=8, num_out_ch=3, upscale=4,
                 conv='BSConvU', upsampler='pixelshuffledirect', p=0.25):
        super(MSVANet, self).__init__()
        kwargs = {'padding': 1}
        if conv == 'BSConvS':
            kwargs = {'p': p}
        print(conv)
        if conv == 'DepthWiseConv':
            self.conv = DepthWiseConv
        elif conv == 'BSConvU':
            self.conv = BSConvU
        else:
            self.conv = nn.Conv2d
        self.fea_conv = self.conv(num_in_ch * 4, num_feat, kernel_size=3, **kwargs)

        self.B1 = MSAB(in_channels=num_feat, out_channels=num_feat, conv=self.conv, p=p)
        self.B2 = MSAB(in_channels=num_feat, out_channels=num_feat, conv=self.conv, p=p)
        self.B3 = MSAB(in_channels=num_feat, out_channels=num_feat, conv=self.conv, p=p)
        self.B4 = MSAB(in_channels=num_feat, out_channels=num_feat, conv=self.conv, p=p)
        self.B5 = MSAB(in_channels=num_feat, out_channels=num_feat, conv=self.conv, p=p)
        self.B6 = MSAB(in_channels=num_feat, out_channels=num_feat, conv=self.conv, p=p)
        self.B7 = MSAB(in_channels=num_feat, out_channels=num_feat, conv=self.conv, p=p)
        self.B8 = MSAB(in_channels=num_feat, out_channels=num_feat, conv=self.conv, p=p)

        self.c1 = nn.Conv2d(num_feat * num_block, num_feat, 1)
        self.GELU = nn.GELU()

        self.c2 = self.conv(num_feat, num_feat, kernel_size=3, **kwargs)

        if upsampler == 'pixelshuffledirect':
            self.upsampler = Upsamplers.PixelShuffleDirect(scale=upscale, num_feat=num_feat, num_out_ch=num_out_ch)
        elif upsampler == 'pixelshuffleblock':
            self.upsampler = Upsamplers.PixelShuffleBlcok(in_feat=num_feat, num_feat=num_feat, num_out_ch=num_out_ch)
        elif upsampler == 'nearestconv':
            self.upsampler = Upsamplers.NearestConv(in_ch=num_feat, num_feat=num_feat, num_out_ch=num_out_ch)
        elif upsampler == 'pa':
            self.upsampler = Upsamplers.PA_UP(nf=num_feat, unf=24, out_nc=num_out_ch)
        else:
            raise NotImplementedError(("Check the Upsampeler. None or not support yet"))

    def forward(self, input):
        input = torch.cat([input, input, input, input], dim=1)
        out_fea = self.fea_conv(input)
        out_B1 = self.B1(out_fea)
        out_B2 = self.B2(out_B1)
        out_B3 = self.B3(out_B2)
        out_B4 = self.B4(out_B3)
        out_B5 = self.B5(out_B4)
        out_B6 = self.B6(out_B5)
        out_B7 = self.B7(out_B6)
        out_B8 = self.B8(out_B7)

        trunk = torch.cat([out_B1, out_B2, out_B3, out_B4, out_B5, out_B6, out_B7, out_B8], dim=1)
        out_B = self.c1(trunk)
        out_B = self.GELU(out_B)

        out_lr = self.c2(out_B) + out_fea

        output = self.upsampler(out_lr)

        return output