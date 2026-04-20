# Reference: https://github.com/yxlu-0102/MP-SENet/blob/main/models/generator.py

import torch
import torch.nn as nn
from einops import rearrange
from models.lsigmoid import LearnableSigmoid2D
import torch.nn.functional as F
from torch.nn import init
from torch.nn.parameter import Parameter
from functools import partial
from einops import rearrange
from mamba2_minimal_main.nd_mamba2 import Mamba2, Mamba2Config, InferenceCache,FNdMamba2_2d, TNdMamba2_2d
from mamba2_minimal_main.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
from mamba2_minimal_main.mixer_seq_simple import _init_weights
#from models.DWConv import get_dwconv_layer2d, get_dwconv
import yaml
from joblib import Parallel, delayed
from pesq import pesq

class SSM(nn.Module):
    """轻量级状态空间模型（用于捕捉全局时序相关性）"""
    def __init__(self, input_dim, hidden_dim=64):
        super(SSM, self).__init__()
        self.A = nn.Parameter(torch.randn(input_dim, hidden_dim))  # 全局状态矩阵
        self.B = nn.Parameter(torch.randn(hidden_dim, hidden_dim))  # 隐藏状态转移矩阵
        self.sigma = nn.Parameter(torch.tensor(0.5))  # 动态阈值参数（需训练）

    def forward(self, x):
        # 将输入展平为二维： (channels, batch * time * freq )
        x_flat = x.view(x.size(1), -1)         # -1 自动计算总元素数
        hidden_flat  = self.A @ x_flat  # 全局状态更新
        # 恢复隐藏状态的四维结构： (batch, time, freq, hidden_dim)
        hidden = hidden_flat.view(x.size(0), x.size(2), x.size(3), -1).permute(0, 3, 1, 2)
        #print("hidden:",hidden.shape)
        return hidden, self.sigma  # 返回隐藏状态和阈值

class HybridConv(nn.Module):
    """混合卷积模块（局部特征提取 + 全局状态建模）"""
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(HybridConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=1),
            nn.ReLU(inplace=True),
            nn.InstanceNorm2d(out_channels, affine=True)
        )
        self.ssm = SSM(out_channels)  # 状态空间模型

    def forward(self, x):
        # 局部特征提取
        #print("x:",x.shape)
        conv_out = self.conv(x)
        # 全局状态建模
        hidden, sigma = self.ssm(conv_out)
        return hidden, sigma
        
class DenseBlock(nn.Module):
    """
    DenseBlock 模块，，集成混合卷积和动态路径选择。
    """
    def __init__(self, cfg, depth=4):
        super(DenseBlock, self).__init__()
        self.cfg = cfg
        self.depth = depth
        self.hid_feature = cfg['hid_feature']
        self.threshold_theta = cfg['threshold_theta']  # 新增阈值参数
       
        self.layers = nn.ModuleList()
        for i in range(depth):   
        
            in_channels = self.hid_feature * (i + 1)
            self.layers.append(HybridConv(in_channels, self.hid_feature))
            
        
    def forward(self, x):
        device = x.device  # 获取输入张量的设备
        skip = x  # 初始跳跃连接输入
        for i, layer in enumerate(self.layers):
            hidden, sigma = layer(skip)  # 输出隐藏状态和阈值
            
            # 动态路径选择
            if sigma > self.threshold_theta:
                # 高显著性特征：融合历史信息（增强鲁棒性）
                hidden = torch.cat([hidden, skip], dim=1)
                # 根据当前层的深度 i 动态创建卷积层
                adjust_conv = nn.Conv2d(self.hid_feature * (i + 2), self.hid_feature, kernel_size=1)
                adjust_conv = adjust_conv.to(device)  # 将调整卷积层移动到相同的设备
                # 调整通道数，以匹配下一层的输入
                hidden = adjust_conv(hidden)
            else:
                # 低显著性特征：直接传递（减少计算量）
                hidden = hidden
            # 更新跳跃连接
            skip = torch.cat([skip, hidden], dim=1)
                        
        return hidden
        
class DenseEncoder(nn.Module):
    def __init__(self, cfg):
        super(DenseEncoder, self).__init__()
        self.cfg = cfg
        self.input_channel = cfg['input_channel']
        self.hid_feature = cfg['hid_feature']

        self.dense_conv_1 = nn.Sequential(
            nn.Conv2d(self.input_channel, self.hid_feature, (1, 1)),
            nn.InstanceNorm2d(self.hid_feature, affine=True),
            nn.PReLU(self.hid_feature)
        )

        self.dense_block = DenseBlock(cfg)

        self.dense_conv_2 = nn.Sequential(
            nn.Conv2d(self.hid_feature, self.hid_feature, (1, 3), stride=(1, 2)),
            nn.InstanceNorm2d(self.hid_feature, affine=True),
            nn.PReLU(self.hid_feature)
        )

    def forward(self, x):
        x = self.dense_conv_1(x)  # [batch, hid_feature, time, freq]        
        x = self.dense_block(x)   # [batch, hid_feature, time, freq]
        x = self.dense_conv_2(x)  # [batch, hid_feature, time, freq//2]
        return x

class MagDecoder(nn.Module):
    def __init__(self, cfg):
        super(MagDecoder, self).__init__()
        self.dense_block = DenseBlock(cfg)
        self.hid_feature = cfg['hid_feature']#64
        self.output_channel = cfg['output_channel']
        self.n_fft = cfg['n_fft']#400
        self.beta = 2

        self.mask_conv = nn.Sequential(
            nn.ConvTranspose2d(self.hid_feature, self.hid_feature, (1, 3), stride=(1, 2)),
            nn.Conv2d(self.hid_feature, self.output_channel, (1, 1)),
            nn.InstanceNorm2d(self.output_channel, affine=True),
            nn.PReLU(self.output_channel),
            nn.Conv2d(self.output_channel, self.output_channel, (1, 1))
        )
        self.lsigmoid = LearnableSigmoid2D(self.n_fft // 2 + 1, beta=self.beta)

    def forward(self, x):
        x = self.dense_block(x)#[1,64,128,128]
        x = self.mask_conv(x)#[4,1,257,257]
        x = x.permute(0, 3, 2, 1).squeeze(-1)#[4,257,257]
        #print("x:",x.shape)
        x = self.lsigmoid(x)#[4,257,257]
        x = x.permute(0, 2, 1).unsqueeze(1)#[4,1,257,257]
        return x

class PhaseDecoder(nn.Module):
    def __init__(self, cfg):
        super(PhaseDecoder, self).__init__()
        self.dense_block = DenseBlock(cfg)
        self.hid_feature = cfg['hid_feature']
        self.output_channel = cfg['output_channel']

        self.phase_conv = nn.Sequential(
            nn.ConvTranspose2d(self.hid_feature, self.hid_feature, (1, 3), stride=(1, 2)),
            nn.InstanceNorm2d(self.hid_feature, affine=True),
            nn.PReLU(self.hid_feature)
        )

        self.phase_conv_r = nn.Conv2d(self.hid_feature, self.output_channel, (1, 1))
        self.phase_conv_i = nn.Conv2d(self.hid_feature, self.output_channel, (1, 1))

    def forward(self, x):
        x = self.dense_block(x)
        x = self.phase_conv(x)
        x_r = self.phase_conv_r(x)
        x_i = self.phase_conv_i(x)
        x = torch.atan2(x_i, x_r)
        return x
        
class RealConv2d_Encoder(nn.Module):

    def __init__(
                    self,
                    in_channels,
                    out_channels,
                    kernel_size=(1,1),
                    stride=(1,1),
                    padding=(0,0),
                    dilation=(1,1),
                    groups=1,
                ):
        '''
            in_channels: real+imag
            out_channels: real+imag
        '''
        super(RealConv2d_Encoder, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size = kernel_size, stride = stride, padding = padding, dilation = dilation, groups = groups)

    def forward(self, inputs):
        # inputs : N C F T
        out = self.conv(inputs)
        out = out[...,:inputs.shape[-1]]
        return out     
        
class DSConv2d_Real(nn.Module):
    """
    1D convolutional block:
        Conv1x1 - PReLU - Norm - DConv - PReLU - Norm - SConv
    """

    def __init__(self,
                 in_channels,
                 conv_channels,
                 dilation1,
                 dilation2,
                 kernel_size=3,
                 causal=False):
        super(DSConv2d_Real, self).__init__()
        # 1x1 conv
        self.conv1x1 = RealConv2d_Encoder(in_channels, conv_channels, kernel_size=(1, 1), stride=(1, 1), padding=(0,0))
        
        self.bi_gru = nn.GRU(input_size=conv_channels,  # MambaBlock 输出的维度
                             hidden_size=conv_channels//2,       # 隐层维度
                             num_layers=2,       # GRU 层数
                             batch_first=True,             # 确保 batch 维度是第一个维度
                             bidirectional=True)           # 双向 GRU 
        
        self.prelu = nn.PReLU()
        self.layernorm_conv1 = nn.LayerNorm(in_channels)
        dconv_pad1 = (dilation1 * (kernel_size - 1)) // 2 if not causal else (
            dilation1 * (kernel_size - 1))
        dconv_pad2 = (dilation2 * (kernel_size - 1)) // 2 if not causal else (
            dilation2 * (kernel_size - 1))
        # depthwise conv
        self.dconv1 = RealConv2d_Encoder(conv_channels, conv_channels, kernel_size=(3, kernel_size), stride=(1, 1), padding=(1,dconv_pad1), dilation = (1,dilation1))
        self.dconv2 = RealConv2d_Encoder(conv_channels, conv_channels, kernel_size=(3, kernel_size), stride=(1, 1), padding=(1,dconv_pad2), dilation = (1,dilation2))
        self.layernorm_conv2 = nn.LayerNorm(conv_channels)
        # 1x1 conv cross channel
        self.sconv = RealConv2d_Encoder(conv_channels, in_channels, kernel_size=(1, 1), stride=(1, 1), padding=(0,0))
        # different padding way
        self.causal = causal
        #self.linear2 = Real_Linear(in_channels, in_channels)
        self.dropout = nn.Dropout(p=0.1)
        #self.relu = nn.ReLU()
        # self.se = SELayer(in_channels)

    def forward(self, x):
        # N C F T
        y = self.layernorm_conv1(x.transpose(1,3)).transpose(1,3)
        y = self.conv1x1(y)
        b, c, t, f = y.shape
        y = y.view(b, t * f, c)
        y,_ = self.bi_gru(y)
        y = rearrange(y, 'b (t f) c -> b c t f', f=f, t=t)
        y = self.prelu(y)
        
        y1 = self.dconv1(y)
        y2 = self.dconv2(y)
        
        y = y1 * torch.sigmoid(y2)
        y = self.layernorm_conv2(y.transpose(1,3)).transpose(1,3)
        y = y * torch.sigmoid(y)
        y = self.sconv(y)
        y = self.dropout(y)
        y = x + y
        
        return y
        
class Real_Linear(nn.Module):

    def __init__(
                    self,
                    in_dim,
                    out_dim
                ):
        super(Real_Linear, self).__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, inputs):
        # N, *, F
        out = self.linear(inputs)
        return out
         
class TFMambaBlock(nn.Module):
    def __init__(
        self,
        cfg   
    ):
        super(TFMambaBlock, self).__init__()
        self.cfg = cfg
        self.hid_feature = cfg['hid_feature']
        #self.args = args
        
        self.layernorm_linear = nn.LayerNorm(self.hid_feature)
        self.linear1 = Real_Linear(self.hid_feature, self.hid_feature//2)
        
        self.time_mamba = nn.ModuleList([TNdMamba2_2d(self.hid_feature//2, self.hid_feature, self.hid_feature//2) for _ in range(1)])
        self.freq_mamba = nn.ModuleList([FNdMamba2_2d(self.hid_feature//2, self.hid_feature, self.hid_feature//2) for _ in range(1)])
        
        # Initialize ConvTranspose1d layers
        #self.tlinear = nn.ConvTranspose2d(self.hid_feature//2, self.hid_feature//2, 1, stride=1)
        #self.flinear = nn.ConvTranspose2d(self.hid_feature//2, self.hid_feature//2, 1, stride=1)
        self.dropout = nn.Dropout(p=0.1)
        
    def forward(self, x):
        b, c, t, f = x.size()#[1, 64, 128, 128]
        x = self.layernorm_linear(x.transpose(1, 3))
        x = self.linear1(x).transpose(1, 3)#改变模型的输入通道数维度/2[1, 32, 128, 128]
        #print("x:",x.shape)
        #assert not torch.isnan(x).any(), "NaN detected in x2"
        for mamba_layer in self.time_mamba:
            x1 = mamba_layer(x)#[1, 32, 128, 128] BCTF #[128, 128, 32]     
        x = x1 + x #[1, 32, 128, 128] BCTF#[128,128,64]        
        #assert not torch.isnan(x).any(), "NaN detected in x3"
        for mamba_layer in self.freq_mamba:
            x2 = mamba_layer(x) #[1, 32, 128, 128] BCTF 
        #assert not torch.isnan(x2).any(), "NaN detected in x5"
        x = x2 + x
        #print("x:",x.shape)
        x = self.dropout(x)
        return x
        
class SEMamba(nn.Module):
    def __init__(self, cfg):
        super(SEMamba, self).__init__()
        self.cfg = cfg
        self.num_tscblocks = cfg['num_tfmamba'] if cfg['num_tfmamba'] is not None else 4
        self.inchannel = cfg['hid_feature']
        # Initialize dense encoder
        self.dense_encoder = DenseEncoder(cfg)

        # Initialize Mamba2-based blocks
        self.TSMamba = nn.ModuleList([TFMambaBlock(cfg) for _ in range(self.num_tscblocks)])
        
        dilation = [1, 2, 4, 8]
        self.dsconv_real = nn.ModuleList()        
        for idx in range(len(dilation)):
            self.dsconv_real.append(DSConv2d_Real(self.inchannel//2, 16, dilation1=dilation[idx], dilation2=dilation[len(dilation)-idx-1]))
        self.layernorm_linear = nn.LayerNorm(self.inchannel//2)
        self.linear2 = Real_Linear(self.inchannel//2, self.inchannel)
        # Initialize decoders
        self.mask_decoder = MagDecoder(cfg)
        self.phase_decoder = PhaseDecoder(cfg)

    def forward(self, noisy_mag, noisy_pha):     
        noisy_mag = noisy_mag.unsqueeze(1).permute(0, 1, 3, 2) # [B, 1, T, F]
        #assert torch.isnan(noisy_mag).sum() == 0, print(noisy_mag)
        noisy_pha = noisy_pha.unsqueeze(1).permute(0, 1, 3, 2)
        x = torch.cat((noisy_mag, noisy_pha), dim=1) # [B, 2, T, F]      
        x = self.dense_encoder(x)#[4, 64, 128, 128]
        #print("x:",x.shape)
        for i in range(self.num_tscblocks):
            y = self.TSMamba[i](x)            
            # 同时循环遍历每个 dsconv_real 层
            for dsconv in self.dsconv_real:
                y = dsconv(y)
            y = self.layernorm_linear(y.transpose(1,3))
            y = self.linear2(y).transpose(1,3) #[4,64,192,128]
            x = x + y
        #print("x:",x.shape)
        #print("noisy_mag:",noisy_mag.shape)
        denoised_mag = (noisy_mag * self.mask_decoder(x)).permute(0, 3, 2, 1).squeeze(-1)#[1,257,192]BFT
        denoised_pha = self.phase_decoder(x).permute(0, 3, 2, 1).squeeze(-1)#[1,257,192]BFT
        denoised_com = torch.stack(
            (denoised_mag * torch.cos(denoised_pha), denoised_mag * torch.sin(denoised_pha)),
            dim=-1
        )        
        return denoised_mag, denoised_pha, denoised_com
        
def phase_losses(phase_r, phase_g, h):

    dim_freq = h.n_fft // 2 + 1
    dim_time = phase_r.size(-1)

    gd_matrix = (torch.triu(torch.ones(dim_freq, dim_freq), diagonal=1) - torch.triu(torch.ones(dim_freq, dim_freq), diagonal=2) - torch.eye(dim_freq)).to(phase_g.device)
    gd_r = torch.matmul(phase_r.permute(0, 2, 1), gd_matrix)
    gd_g = torch.matmul(phase_g.permute(0, 2, 1), gd_matrix)

    iaf_matrix = (torch.triu(torch.ones(dim_time, dim_time), diagonal=1) - torch.triu(torch.ones(dim_time, dim_time), diagonal=2) - torch.eye(dim_time)).to(phase_g.device)
    iaf_r = torch.matmul(phase_r, iaf_matrix)
    iaf_g = torch.matmul(phase_g, iaf_matrix)

    ip_loss = torch.mean(anti_wrapping_function(phase_r-phase_g))
    gd_loss = torch.mean(anti_wrapping_function(gd_r-gd_g))
    iaf_loss = torch.mean(anti_wrapping_function(iaf_r-iaf_g))

    return ip_loss, gd_loss, iaf_loss


def anti_wrapping_function(x):

    return torch.abs(x - torch.round(x / (2 * np.pi)) * 2 * np.pi)


def pesq_score(utts_r, utts_g, h):

    pesq_score = Parallel(n_jobs=30)(delayed(eval_pesq)(
                            utts_r[i].squeeze().cpu().numpy(),
                            utts_g[i].squeeze().cpu().numpy(), 
                            h.sampling_rate)
                          for i in range(len(utts_r)))
    pesq_score = np.mean(pesq_score)

    return pesq_score


def eval_pesq(clean_utt, esti_utt, sr):
    try:
        pesq_score = pesq(sr, clean_utt, esti_utt)
    except:
        # error can happen due to silent period
        pesq_score = -1

    return pesq_score
import numpy as np
def numParams(net):
    num = 0
    for param in net.parameters():
        if param.requires_grad:
            num += int(np.prod(param.size()))
    return num
if __name__ == '__main__':
    x = torch.FloatTensor(1, 2, 192, 257)
    noisy_mag, noisy_pha = x[:,0,:,:].permute(0,2,1), x[:,1,:,:].permute(0,2,1)
    #加载 YAML 文件并将其内容传递给 cfg
    with open('models/config.yaml', 'r') as file:
        cfg = yaml.safe_load(file) # 将 YAML 文件内容加载为字典
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model= SEMamba(cfg) 
    model.to(device)
    # 将输入张量也移动到 GPU 上
    #noisy_mag = noisy_mag.to(device)
    #noisy_pha = noisy_pha.to(device)
    noisy_mag = noisy_mag.to(device)
    noisy_pha = noisy_pha.to(device)
    denoised_mag, denoised_pha, denoised_com = model(noisy_mag,noisy_pha)
    print("denoised_com shape:", denoised_com.shape)
    print('The number of parameters of the model is:%.5d' % numParams(model))