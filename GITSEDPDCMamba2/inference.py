from __future__ import absolute_import, division, print_function, unicode_literals
from mamba2_minimal_main.mamba2_yuan import Mamba2Config
from models.NewFilediaBi import SEMamba
import glob
import os
import argparse
import json
#from re import S
import torch
import librosa
from env import AttrDict
from data.dataset import mag_pha_stft, mag_pha_istft
import soundfile as sf
import torch.nn.functional as F
h = None
device = None

def load_checkpoint(filepath, device):
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(filepath, map_location=device)
    print("Complete.")
    return checkpoint_dict

def scan_checkpoint(cp_dir, prefix):
    pattern = os.path.join(cp_dir, prefix + '*')
    cp_list = glob.glob(pattern)
    if len(cp_list) == 0:
        return ''
    return sorted(cp_list)[-1]
def pad_audio(audio, target_length):
    # 如果音频长度小于目标长度，在末尾填充零值
    original_length = audio.size(-1)
    pad_length = target_length - audio.size(-1)
    if pad_length > 0:
        audio = F.pad(audio, (0, pad_length))  # 填充到目标长度
    elif pad_length < 0:
        # 如果音频长度大于目标长度，截取到目标长度
        audio = audio[..., :target_length]
    return audio, original_length
    
def pad_audio_with_clean(audio_g, clean_wav, original_length):
    """
    用干净语音的部分填充增强后的音频，确保增强音频的长度和干净语音的长度一致。
    """
    # 获取目标填充长度
    win_length = audio_g.size(-1)
    
    pad_length = original_length - win_length
    
    # 如果填充长度大于0，使用干净语音对应的部分进行填充
    if pad_length > 0:
        # 截取干净语音的对应部分
        clean_segment = clean_wav[win_length:win_length + pad_length].to(device)
        audio_g = F.pad(audio_g, (0, pad_length))  # 先填充到目标长度
        audio_g[:, -pad_length:] = clean_segment  # 用干净语音填充增强后的音频
    elif pad_length < 0:
        # 如果音频长度大于目标长度，则截取到目标长度
        audio_g = audio_g[..., :original_length]
        
    return audio_g    
    
def inference(a):
    model = SEMamba(h).to(device)

    state_dict = load_checkpoint(a.checkpoint_file, device)
    #保存时有 module. 前缀，而加载时没有，则可以手动移除
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict['generator'])

    with open(a.input_test_file, 'r', encoding='utf-8') as fi:
        test_indexes = [x.split('|')[0] for x in fi.read().split('\n') if len(x) > 0]

    os.makedirs(a.output_dir, exist_ok=True)

    model.eval()

    with torch.no_grad():
        for i, index in enumerate(test_indexes):
            print(index)
            noisy_wav, _ = librosa.load(os.path.join(a.input_noisy_wavs_dir, index+'.wav'), sr=h.sampling_rate)
            clean_wav, _ = librosa.load(os.path.join(a.input_clean_wavs_dir, index+'.wav'), sr=h.sampling_rate)  # 获取干净语音
            noisy_wav = torch.FloatTensor(noisy_wav).to(device)
            clean_wav = torch.FloatTensor(clean_wav).to(device)
            #归一化
            norm_factor = torch.sqrt(len(noisy_wav) / torch.sum(noisy_wav ** 2.0)).to(device)
            noisy_wav = (noisy_wav * norm_factor).unsqueeze(0)
            
            #print("11111:",wav_len)
            noisy_wav,original_length = pad_audio(noisy_wav, h.segment_size)
            #print("22222:",noisy_wav.shape)
            noisy_amp, noisy_pha, noisy_com = mag_pha_stft(noisy_wav, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            
            amp_g, pha_g, com_g = model(noisy_amp, noisy_pha)
            audio_g = mag_pha_istft(amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)            
            
            #print(audio_g.shape)            
            audio_g = audio_g / norm_factor
            
            # 用干净语音填充增强后的音频
            audio_g = pad_audio_with_clean(audio_g, clean_wav, original_length)
            
            output_file = os.path.join(a.output_dir, index+'.wav')

            sf.write(output_file, audio_g.squeeze().cpu().numpy(), h.sampling_rate, 'PCM_16')


def main():
    print('Initializing Inference Process..')

    parser = argparse.ArgumentParser()
    parser.add_argument('--input_clean_wavs_dir', default='/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/VoiceBank+DEMAND/wavs_clean/wav_clean',
                        help='Directory containing clean audio files.')
    parser.add_argument('--input_noisy_wavs_dir', default='/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/VoiceBank+DEMAND/wavs_noisy/wav_noisy',
                        help='Directory containing noisy audio files.')
    parser.add_argument('--input_test_file', default='/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/VoiceBank+DEMAND/test.txt',
                        help='File listing test audio indices.')
    parser.add_argument('--output_dir', default='cp_semambadiaBi/enhanced1',
                        help='Directory to save enhanced audio files.')
    parser.add_argument('--checkpoint_file', default='cp_semambadiaBi/g_0173400',
                        help='Path to the model checkpoint file (required).')
    a = parser.parse_args()

    config_file = os.path.join(os.path.split(a.checkpoint_file)[0], 'config.json')
    with open(config_file) as f:
        data = f.read()

    global h
    json_config = json.loads(data)
    h = AttrDict(json_config)

    torch.manual_seed(h.seed)
    global device
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    inference(a)


if __name__ == '__main__':
    main()

