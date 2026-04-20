import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import os
import time
import argparse
import json
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DistributedSampler, DataLoader
import torch.multiprocessing as mp
from torch.distributed import init_process_group
from torch.nn.parallel import DistributedDataParallel
from env import AttrDict, build_env
from data.dataset import Dataset, mag_pha_stft, mag_pha_istft, get_dataset_filelist
from models.NewFilediaBi import SEMamba, pesq_score, phase_losses
from models.discriminator import MetricDiscriminator, batch_pesq
from utils import scan_checkpoint, load_checkpoint, save_checkpoint
import yaml
import soundfile as sf
from mamba2_minimal_main.nd_mamba2 import Mamba2Config
import numpy as np
import logging
# 初始化日志记录器
import pandas as pd
import torch.distributed as dist
from collections import deque

torch.backends.cudnn.benchmark = True
mp.set_start_method('spawn', force=True)
torch.multiprocessing.set_sharing_strategy('file_system')

def train(rank, a, h):
    if h.num_gpus > 1:
        init_process_group(backend=h.dist_config['dist_backend'], init_method=h.dist_config['dist_url'],
                           world_size=h.dist_config['world_size'] * h.num_gpus, rank=rank)

    torch.cuda.manual_seed(h.seed)
    device = torch.device('cuda:{:d}'.format(rank))
    # 从配置文件加载动态阈值
    #self.threshold_theta = h.threshold_theta
    generator = SEMamba(h).to(device)
    discriminator = MetricDiscriminator().to(device)

    if rank == 0:
        print(generator)
        num_params = 0
        for p in generator.parameters():
            num_params += p.numel()
        print("Generator Parameters : ", num_params)
        os.makedirs(a.checkpoint_path, exist_ok=True)
        os.makedirs(os.path.join(a.checkpoint_path, 'logs'), exist_ok=True)
        print("checkpoints directory : ", a.checkpoint_path)

    if os.path.isdir(a.checkpoint_path):
        cp_g = scan_checkpoint(a.checkpoint_path, 'g_')
        cp_do = scan_checkpoint(a.checkpoint_path, 'do_')
    
    steps = 0
    if cp_g is None or cp_do is None:
        state_dict_do = None
        last_epoch = -1
    else:
        state_dict_g = load_checkpoint(cp_g, device)
        state_dict_do = load_checkpoint(cp_do, device)
        generator.load_state_dict(state_dict_g['generator'])
        discriminator.load_state_dict(state_dict_do['discriminator'])
        steps = state_dict_do['steps'] + 1
        last_epoch = state_dict_do['epoch']
    
    if h.num_gpus > 1:
        generator = DistributedDataParallel(generator, find_unused_parameters=False, device_ids=[rank]).to(device)    

        discriminator = DistributedDataParallel(discriminator, device_ids=[rank]).to(device)

    optim_g = torch.optim.AdamW(generator.parameters(), h.learning_rate, betas=[h.adam_b1, h.adam_b2])
    optim_d = torch.optim.AdamW(discriminator.parameters(), h.learning_rate, betas=[h.adam_b1, h.adam_b2])

    if state_dict_do is not None:
        optim_g.load_state_dict(state_dict_do['optim_g'])
        optim_d.load_state_dict(state_dict_do['optim_d'])

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=h.lr_decay, last_epoch=last_epoch)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=h.lr_decay, last_epoch=last_epoch)

    training_indexes, validation_indexes = get_dataset_filelist(a)

    trainset = Dataset(training_indexes, a.input_clean_wavs_dir, a.input_noisy_wavs_dir,
                       h.segment_size, h.n_fft, h.hop_size, h.win_size, h.sampling_rate, h.compress_factor,
                       split=True, n_cache_reuse=0, shuffle=False if h.num_gpus > 1 else True, device=device)

    train_sampler = DistributedSampler(trainset) if h.num_gpus > 1 else None

    train_loader = DataLoader(trainset, num_workers=h.num_workers, shuffle=False,
                              sampler=train_sampler,
                              batch_size=h.batch_size,
                              pin_memory=False,
                              drop_last=True,
                              persistent_workers=True)
    if rank == 0:
        validset = Dataset(validation_indexes, a.input_clean_wavs_dir, a.input_noisy_wavs_dir,
                           h.segment_size, h.n_fft, h.hop_size, h.win_size, h.sampling_rate, h.compress_factor,
                           split=True, shuffle=False, n_cache_reuse=0, device=device)
        
        validation_loader = DataLoader(validset, num_workers=2, shuffle=False,
                                       sampler=None,
                                       batch_size=2,
                                       pin_memory=False,
                                       drop_last=True)
        sw = SummaryWriter(os.path.join(a.checkpoint_path, 'logs'))                               

    generator.train()
    discriminator.train()
    # 设置日志记录器
    def setup_logger(log_file):
        logger = logging.getLogger('validation_logger')
        logger.setLevel(logging.INFO)
    # 创建文件处理器
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
    # 创建日志格式
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
    # 添加处理器到日志记录器
        logger.addHandler(file_handler)
        return logger    
    
    def pad_audio(audio, target_length):
    # 如果音频长度小于目标长度，在末尾填充零值
        pad_length = target_length - audio.size(-1)
        if pad_length > 0:
            audio = F.pad(audio, (0, pad_length))  # 填充到目标长度
        return audio
    # 初始化在训练循环外
    #window_size = 50  # 可调整窗口大小
    
    def calculate_window_size(
        sampling_rate: int,
        segment_size: int,
        batch_size: int,
        num_gpus: int,
        time_window_seconds: float = 1800  # 默认30分钟
    ) -> int:
        single_sample_duration = segment_size / sampling_rate
        total_batch_duration = single_sample_duration * batch_size * num_gpus
        window_size = int(time_window_seconds / total_batch_duration)
        return max(30, window_size)  # 至少保留30个数据点保证统计意义
    window_size = calculate_window_size(
                sampling_rate=16000,
                segment_size=32000,
                batch_size=4,
                num_gpus=4,
                time_window_seconds=3200  # 调整为 window_size=100
            )
    loss_weights = {
        'loss_metric': 0.05,
        'mag_loss': 0.9,
        'phase_loss': 0.3,
        'com_loss': 0.1,
        'time_loss': 0.2,
    }

    loss_history = {
        'loss_metric': deque(maxlen=window_size),
        'mag_loss': deque(maxlen=window_size),
        'phase_loss': deque(maxlen=window_size),
        'com_loss': deque(maxlen=window_size),
        'time_loss': deque(maxlen=window_size),
    }
    
    def adjust_weights(loss_history, loss_weights, window_size=50, smoothing=0.5):
        ema_dict = {}
        var_dict = {}
        
        # 计算各损失项的EMA和方差
        for loss_name in loss_weights:
            history = list(loss_history[loss_name])
            if len(history) < window_size:
                #print(f"Skipping {loss_name}: history length {len(history)} < {window_size}")
                continue
            #归一化损失值
            recent = torch.tensor(history[-window_size:])
            recent_normalized = (recent - recent.mean()) / (recent.std() + 1e-8)
            
            ema = recent_normalized.mean().item()
            var = recent_normalized.var().item()
            ema_dict[loss_name] = ema
            var_dict[loss_name] = var
        # 即使数据不足，也返回空的统计信息
        #return loss_weights, ema_dict, var_dict

        if not ema_dict:
            return loss_weights
        
        # 动态权重范围（初期放宽，后期收紧）
        min_weight = max(0.05, 0.1 - 0.01 * (steps // 10000))  # 示例：每10000步收紧下限
        max_weight = min(0.95, 0.9 + 0.01 * (steps // 10000))
        
        # 计算调整因子（抑制高方差损失）
        total_ema = sum(ema_dict.values()) + 1e-8
        avg_var = sum(var_dict.values()) / len(var_dict) + 1e-8
    
        factors = {
            loss_name: (ema / total_ema) / (1 + (var / avg_var))
            for loss_name, (ema, var) in zip(ema_dict.keys(), zip(ema_dict.values(), var_dict.values
    ()))
        }
        # 归一化因子并更新权重
        total_factor = sum(factors.values()) + 1e-8
        initial_total = sum(loss_weights.values())
        factors = {k: (v / total_factor) * initial_total for k, v in factors.items()}
    
        # 平滑更新权重
        for loss_name in factors:
            new_weight = smoothing * loss_weights[loss_name] + (1 - smoothing) * factors[loss_name]
            loss_weights[loss_name] = max(min_weight, min(max_weight, new_weight))
            #print(f"Updated {loss_name}: {loss_weights[loss_name]}")  # 调试输出   
        return loss_weights                    
        
        
    #log_columns = ["step", "loss_total", "loss_metric", "mag_loss", "phase_loss", 
    #           "com_loss", "time_loss", "pesq_score", "weight_metric", 
    #           "weight_mag", "weight_phase", "weight_com", "weight_time"]
    #log_df = pd.DataFrame(columns=log_columns)
    
    for epoch in range(max(0, last_epoch), a.training_epochs):        
        if rank == 0:
            start = time.time()
            print("Epoch: {}".format(epoch+1))

        if h.num_gpus > 1:
            train_sampler.set_epoch(epoch)
    
        for i, batch in enumerate(train_loader):
            #print(f"Batch {i}: {batch}")

            if rank == 0:
                start_b = time.time()
            clean_audio, clean_mag, clean_pha, clean_com, noisy_mag, noisy_pha = batch # [B, 1, F, T], F = nfft // 2+ 1, T = nframes
            clean_audio = torch.autograd.Variable(clean_audio.to(device, non_blocking=True))
            clean_mag = torch.autograd.Variable(clean_mag.to(device, non_blocking=True))
            clean_pha = torch.autograd.Variable(clean_pha.to(device, non_blocking=True))
            clean_com = torch.autograd.Variable(clean_com.to(device, non_blocking=True))
            noisy_mag = torch.autograd.Variable(noisy_mag.to(device, non_blocking=True))
            noisy_pha = torch.autograd.Variable(noisy_pha.to(device, non_blocking=True))
            one_labels = torch.ones(h.batch_size).to(device, non_blocking=True)
            
            
            mag_g, pha_g, com_g = generator(noisy_mag, noisy_pha)
            
            #assert torch.isnan(clean_mag).sum() == 0, print(clean_mag)
            #assert torch.isnan(mag_g).sum() == 0, print(mag_g)
            audio_g = mag_pha_istft(mag_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            audio_g = pad_audio(audio_g, clean_audio.size(-1))
            audio_list_r, audio_list_g = list(clean_audio.cpu().numpy()), list(audio_g.detach().cpu().numpy())
            
            #print("audio_g:",audio_g.shape)[1,31897]
            batch_pesq_score = batch_pesq(audio_list_r, audio_list_g)
            #print("batch_pesq_score:",batch_pesq_score)
            # Discriminator
            optim_d.zero_grad()
            metric_r = discriminator(clean_mag, clean_mag)
            metric_g = discriminator(clean_mag, mag_g.detach())
            loss_disc_r = F.mse_loss(one_labels, metric_r.flatten())
            
            if batch_pesq_score is not None:
                loss_disc_g = F.mse_loss(batch_pesq_score.to(device), metric_g.flatten())
            else:
                loss_disc_g = 0
            
            loss_disc_all = loss_disc_r + loss_disc_g
            
            loss_disc_all.backward()
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 3, norm_type=2)
            optim_d.step()                   

            # Generator
            optim_g.zero_grad()

            # L2 Magnitude Loss
            loss_mag = F.mse_loss(clean_mag, mag_g)
            
            # Anti-wrapping Phase Loss
            loss_ip, loss_gd, loss_iaf = phase_losses(clean_pha, pha_g, h)
            loss_pha = loss_ip + loss_gd + loss_iaf
            # L2 Complex Loss
            #print("clean_com:",clean_com.shape)
            #print("com_g:",com_g.shape)
            loss_com = F.mse_loss(clean_com, com_g) * 2
            # Time Loss
            loss_time = F.l1_loss(clean_audio, audio_g)
            # Metric Loss
            metric_g = discriminator(clean_mag, mag_g)
            loss_metric = F.mse_loss(metric_g.flatten(), one_labels)
            loss_history['loss_metric'].append(loss_metric.item())
            loss_history['mag_loss'].append(loss_mag.item())
            loss_history['phase_loss'].append(loss_pha.item())
            loss_history['com_loss'].append(loss_com.item())
            loss_history['time_loss'].append(loss_time.item())
            
            #assert torch.isnan(loss_metric).sum() == 0, print(loss_metric)
            # 动态调整权重.
            ema_dict = {}  # 确保 ema_dict 始终有值
            var_dict = {}
            if rank == 0 and (steps % a.validation_interval == 0):              
                loss_weights = adjust_weights(loss_history, loss_weights, window_size)
                    
                print(f"Updated loss weights at step {steps}: {loss_weights}")                

            # 仅在 rank=0 进程广播
            #if rank == 0:
            #    loss_weight_tensors = {k: torch.tensor(v, device=device) for k, v in loss_weights.items()}

            # 所有进程接收
            #for loss_name, tensor in loss_weight_tensors.items():
            #    dist.broadcast(tensor, src=0)
            #    if rank != 0:
            #        loss_weights[loss_name] = tensor.item()

                
            loss_gen_all = (loss_metric * loss_weights['loss_metric'] +
                            loss_mag * loss_weights['mag_loss'] +
                            loss_pha * loss_weights['phase_loss'] +
                            loss_com * loss_weights['com_loss'] +
                            loss_time * loss_weights['time_loss'])                                    
        
            
            loss_gen_all.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 3, norm_type=2)
            optim_g.step()
            
            if rank == 0:
                # STDOUT logging 每隔指定步数（stdout_interval）打印出当前训练步骤的日志信息
                #包括各个损失值和每个 batch 的训练时间。
                if steps % a.stdout_interval == 0:
                    with torch.no_grad():
                    # 比较生成幅度与真实幅度
                        metric_error = F.mse_loss(metric_g.flatten(), one_labels).item()
                        mag_error = F.mse_loss(clean_mag, mag_g).item()
                        ip_error, gd_error, iaf_error = phase_losses(clean_pha, pha_g, h)
                        pha_error = (loss_ip + loss_gd + loss_iaf).item()
                        com_error = F.mse_loss(clean_com, com_g).item()
                        time_error = F.l1_loss(clean_audio, audio_g).item()
                    print('Steps : {:d}, Gen Loss: {:4.3f}, Disc Loss: {:4.3f}, Metric loss: {:4.3f}, Magnitude Loss : {:4.3f}, Phase Loss : {:4.3f}, Complex Loss : {:4.3f}, Time Loss : {:4.3f}, s/b : {:4.3f}'.
                           format(steps, loss_gen_all, loss_disc_all, metric_error, mag_error, pha_error, com_error, time_error, time.time() - start_b))

                # checkpointing每隔指定步数（checkpoint_interval）保存模型和优化器的状态
                if steps % a.checkpoint_interval == 0 and steps != 0:
                    checkpoint_path = "{}/g_{:07d}".format(a.checkpoint_path, steps)
                    save_checkpoint(checkpoint_path,
                                    {'generator': (generator.module if h.num_gpus > 1 else generator).state_dict()})
                    checkpoint_path = "{}/do_epoch{:03d}_{:07d}".format(a.checkpoint_path, epoch, steps)
                    save_checkpoint(checkpoint_path, 
                                    {'discriminator': (discriminator.module if h.num_gpus > 1 else discriminator).state_dict(),
                                     'optim_g': optim_g.state_dict(), 'optim_d': optim_d.state_dict(), 'steps': steps,
                                     'epoch': epoch})

                # Tensorboard summary logging每隔指定步数（summary_interval）将训练过程中的损失值记录到 TensorBoard 中
                #方便后续查看训练进度和调试。
                if steps % a.summary_interval == 0:
                    sw.add_scalar("Training/Generator Loss", loss_gen_all, steps)
                    sw.add_scalar("Training/Discriminator Loss", loss_disc_all, steps)
                    sw.add_scalar("Training/Metric Loss", metric_error, steps)
                    sw.add_scalar("Training/Magnitude Loss", mag_error, steps)
                    sw.add_scalar("Training/Phase Loss", pha_error, steps)
                    sw.add_scalar("Training/Complex Loss", com_error, steps)
                    sw.add_scalar("Training/Time Loss", time_error, steps)

                # Validation每隔指定步数（validation_interval）在验证集上评估模型的性能
                if steps % a.validation_interval == 0 and steps != 0:
                    #logger = setup_logger(a.checkpoint_path1)
                    generator.eval()
                    torch.cuda.empty_cache()
                    audios_r, audios_g = [], []
                    val_mag_err_tot = 0
                    val_pha_err_tot = 0
                    val_com_err_tot = 0
                    with torch.no_grad():
                        for j, batch in enumerate(validation_loader):
                            #print(f"Batch {j}, clean_audio shape: {batch[0].shape}")
                            clean_audio, clean_mag, clean_pha, clean_com, noisy_mag, noisy_pha = batch # [B, 1, F, T], F = nfft // 2+ 1, T = nframes
                            clean_audio = torch.autograd.Variable(clean_audio.to(device, non_blocking=True))
                            clean_mag = torch.autograd.Variable(clean_mag.to(device, non_blocking=True))
                            clean_pha = torch.autograd.Variable(clean_pha.to(device, non_blocking=True))
                            clean_com = torch.autograd.Variable(clean_com.to(device, non_blocking=True))
                            #print("noisy_magv:",noisy_mag.shape)#(1,257,223)
                            #print("noisy_phav:",noisy_pha.shape)#(1,257,223)
                            
                            #save_dir = '/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/saved_tracks_best'
                            #audio_g_numpy = noisy_audio.squeeze().cpu().numpy()  # 转为 NumPy 数组
                            #file_name = f'generated_audio_{steps}.wav'
                            # 完整文件路径
                            #file_path = os.path.join(save_dir, file_name)                            
                            # 使用 soundfile 保存音频
                            #sf.write(file_path, audio_g_numpy, 16000)  # 16000 是采样率
                            
                            mag_g, pha_g, com_g = generator(noisy_mag.to(device), noisy_pha.to(device))
                            index = f"Validation_{steps}_{j}"
                            audio_g = mag_pha_istft(mag_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                            audio_g = pad_audio(audio_g, clean_audio.size(-1))
                            audios_r += torch.split(clean_audio, 1, dim=0) # [1, T] * B                           
                            #print(f"Skipping empty audio at batch {j}, shape: {audio_g.shape}, type = {type(audio_g)}")#[2,32000]
                            #print(f"Skipping empty audio at batch {j}, shape: {clean_audio.shape}, type = {type(clean_audio)}")#[2,32000]
                            audios_g += torch.split(audio_g, 1, dim=0)
                            #audios_g += audio_g.detach().cpu().numpy()
                            
                            
                            
                            val_mag_err_tot += F.mse_loss(clean_mag, mag_g).item()
                            val_ip_err, val_gd_err, val_iaf_err = phase_losses(clean_pha, pha_g, h)
                            val_pha_err_tot += (val_ip_err + val_gd_err + val_iaf_err).item()
                            val_com_err_tot += F.mse_loss(clean_com, com_g).item()
                            
                        val_mag_err = val_mag_err_tot / (j+1)
                        val_pha_err = val_pha_err_tot / (j+1)
                        val_com_err = val_com_err_tot / (j+1)
                        val_pesq_score = pesq_score(audios_r, audios_g, h).item()
                        
                        print('Steps : {:d}, PESQ Score: {:4.3f}, s/b : {:4.3f}'.
                                format(steps, val_pesq_score, time.time() - start_b))
                        sw.add_scalar("Validation/PESQ Score", val_pesq_score, steps)
                        sw.add_scalar("Validation/Magnitude Loss", val_mag_err, steps)
                        sw.add_scalar("Validation/Phase Loss", val_pha_err, steps)
                        sw.add_scalar("Validation/Complex Loss", val_com_err, steps)
                    # 设置日志文件路径
                    log_file = os.path.join(a.checkpoint_path, 'validation_log.txt')
                    # 获取日志记录器
                    logger = setup_logger(log_file)
                    # 将每次Validation的指标保存到日志文件
                    logger.info(f'Steps : {steps}, PESQ Score: {val_pesq_score:.3f}, '
                                f'Magnitude Loss: {val_mag_err:.3f}, Phase Loss: {val_pha_err:.3f}, '
                                f'Complex Loss: {val_com_err:.3f}')
                    generator.train()

            steps += 1

        scheduler_g.step()
        scheduler_d.step()
        
        if rank == 0:
            print('Time taken for epoch {} is {} sec\n'.format(epoch + 1, int(time.time() - start)))

import resource
def adjust_ulimit():
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    new_soft_limit = min(65535, hard_limit)
    resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft_limit, hard_limit))

def main():
    print('Initializing Training Process..')

    parser = argparse.ArgumentParser()

    parser.add_argument('--group_name', default=None)
    parser.add_argument('--input_clean_wavs_dir', default='/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/VoiceBank+DEMAND/wavs_clean/wav_clean')
    parser.add_argument('--input_noisy_wavs_dir', default='/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/VoiceBank+DEMAND/wavs_noisy/wav_noisy')
    parser.add_argument('--input_training_file', default='/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/VoiceBank+DEMAND/training.txt')
    parser.add_argument('--input_validation_file', default='/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/VoiceBank+DEMAND/test.txt')
    parser.add_argument('--checkpoint_path', default='cp_semambadiaBi')
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--training_epochs', default=200, type=int)
    parser.add_argument('--stdout_interval', default=5, type=int)
    parser.add_argument('--checkpoint_interval', default=2890, type=int)
    parser.add_argument('--summary_interval', default=100, type=int)
    parser.add_argument('--validation_interval', default=2890, type=int)
    parser.add_argument("--weight_strategy", type=str, default="improved", 
                    choices=["fixed", "original", "improved"], 
                    help="权重调整策略选择")
    a = parser.parse_args()

    with open(a.config) as f:
        data = f.read()

    json_config = json.loads(data)
    h = AttrDict(json_config)
    build_env(a.config, 'config.json', a.checkpoint_path)

    torch.manual_seed(h.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        h.num_gpus = torch.cuda.device_count()
        h.batch_size = int(h.batch_size / h.num_gpus)
        print('Batch size per GPU :', h.batch_size)
    else:
        pass

    if h.num_gpus > 1:
        mp.spawn(train, nprocs=h.num_gpus, args=(a, h,))
    else:
        train(0, a, h)


if __name__ == '__main__':
    adjust_ulimit()  # 提升当前进程的文件描述符限制
    torch.multiprocessing.set_sharing_strategy('file_system')
    main()
