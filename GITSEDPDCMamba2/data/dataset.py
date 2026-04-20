import os
import random
import torch
import torch.utils.data
import librosa
import soundfile as sf

def mag_pha_stft(y, n_fft, hop_size, win_size, compress_factor=1.0, center=True):
    # Normalization
    c = torch.sqrt(y.size(-1) / torch.sum((y**2.0), dim=-1))
    y = torch.transpose(y, 0, 1).contiguous()
    y = torch.transpose(y * c, 0, 1).contiguous()
    hann_window = torch.hann_window(win_size).to(y.device)
    stft_spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window,
                           center=center, pad_mode='reflect', normalized=False, return_complex=True)
    mag = torch.abs(stft_spec)
    pha = torch.angle(stft_spec)
    # Magnitude Compression
    mag = torch.pow(mag, compress_factor)
    com = torch.stack((mag*torch.cos(pha), mag*torch.sin(pha)), dim=-1)

    return mag, pha, com


def mag_pha_istft(mag, pha, n_fft, hop_size, win_size, compress_factor=1.0, center=True):
    # Magnitude Decompression
    mag = torch.pow(mag, (1.0/compress_factor))
    com = torch.complex(mag*torch.cos(pha), mag*torch.sin(pha))
    hann_window = torch.hann_window(win_size).to(com.device)
    wav = torch.istft(com, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window, center=center)
    #print("wav:",wav.shape) [2,32000]
    #save_dir1 = "/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/saved_tracks_best"
    #clean_audio_np = wav.detach().squeeze().cpu().numpy()
    #for i in range(clean_audio_np.shape[0]):
    #    print("1:",clean_audio_np[i].shape)
    #clean_audio_filename = os.path.join(save_dir1, f'wav_{index}.wav')
    #sf.write(clean_audio_filename, clean_audio_np, 16000)
    
    return wav


def get_dataset_filelist(a):
    with open(a.input_training_file, 'r', encoding='utf-8') as fi:
        training_indexes = [x.split('|')[0] for x in fi.read().split('\n') if len(x) > 0]

    with open(a.input_validation_file, 'r', encoding='utf-8') as fi:
        validation_indexes = [x.split('|')[0] for x in fi.read().split('\n') if len(x) > 0]

    return training_indexes, validation_indexes


class Dataset(torch.utils.data.Dataset):
    def __init__(self, training_indexes, clean_wavs_dir, noisy_wavs_dir, segment_size, n_fft, hop_size, win_size, 
                sampling_rate, compress_factor, split=True, shuffle=True, n_cache_reuse=1, device=None):
        self.audio_indexes = training_indexes
        random.seed(1234)
        if shuffle:
            random.shuffle(self.audio_indexes)
        self.clean_wavs_dir = clean_wavs_dir
        self.noisy_wavs_dir = noisy_wavs_dir
        self.segment_size = segment_size
        self.sampling_rate = sampling_rate
        self.split = split
        self.n_fft = n_fft
        self.hop_size = hop_size
        self.win_size = win_size
        self.compress_factor = compress_factor
        self.cached_clean_wav = None
        self.cached_noisy_wav = None
        self.n_cache_reuse = n_cache_reuse
        self._cache_ref_count = 0
        self.device = device
        #self.save_dir1 = "/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/saved_tracks_best"
        #self.save_dir2 = "/home/ouyang/1417/Fzh/SEMAMBA2-CMGAN/saved_model"
    def __getitem__(self, index):
        filename = self.audio_indexes[index]
        if self._cache_ref_count == 0:
            clean_audio, _ = librosa.load(os.path.join(self.clean_wavs_dir, filename + '.wav'), sr=self.sampling_rate)
            noisy_audio, _ = librosa.load(os.path.join(self.noisy_wavs_dir, filename + '.wav'), sr=self.sampling_rate)
            
            #clean_audio = clean_audio / torch.max(torch.abs(clean_audio))  # 对音频做最大值归一化
            #noisy_audio = noisy_audio / torch.max(torch.abs(noisy_audio))  # 对音频做最大值归一化

            self.cached_clean_wav = clean_audio
            self.cached_noisy_wav = noisy_audio
            self._cache_ref_count = self.n_cache_reuse
        else:
            clean_audio = self.cached_clean_wav
            noisy_audio = self.cached_noisy_wav
            self._cache_ref_count -= 1
        
        clean_audio, noisy_audio = torch.FloatTensor(clean_audio), torch.FloatTensor(noisy_audio)
        norm_factor = torch.sqrt(len(noisy_audio) / torch.sum(noisy_audio ** 2.0))
        clean_audio = (clean_audio * norm_factor).unsqueeze(0)
        noisy_audio = (noisy_audio * norm_factor).unsqueeze(0)

        assert clean_audio.size(1) == noisy_audio.size(1)

        if self.split:
            if clean_audio.size(1) >= self.segment_size:
                max_audio_start = clean_audio.size(1) - self.segment_size
                audio_start = random.randint(0, max_audio_start)
                clean_audio = clean_audio[:, audio_start: audio_start+self.segment_size]
                noisy_audio = noisy_audio[:, audio_start: audio_start+self.segment_size]
            else:
                clean_audio = torch.nn.functional.pad(clean_audio, (0, self.segment_size - clean_audio.size(1)), 'constant')
                noisy_audio = torch.nn.functional.pad(noisy_audio, (0, self.segment_size - noisy_audio.size(1)), 'constant')
        # 打印音频形状，确认填充后是否正确
        #print(f"Clean audio shape after padding: {clean_audio.shape}")[1, 32000]
        #print(f"Noisy audio shape after padding: {noisy_audio.shape}")[1, 32000]
        
        # 构造文件名
        #clean_audio_filename = os.path.join(self.save_dir1, f'clean_audio_{index}.wav')
        #noisy_audio_filename = os.path.join(self.save_dir2, f'noisy_audio_{index}.wav')
        # 保存音频文件
        #clean_audio_np = clean_audio.squeeze().cpu().numpy()
        #noisy_audio_np = noisy_audio.squeeze().cpu().numpy()
        # 使用 soundfile 保存音频
        #sf.write(clean_audio_filename, clean_audio_np, self.sampling_rate)
        #sf.write(noisy_audio_filename, noisy_audio_np, self.sampling_rate)
        
        clean_mag, clean_pha, clean_com = mag_pha_stft(clean_audio, self.n_fft, self.hop_size, self.win_size, self.compress_factor) #[1, n_fft/2+1, frames]
        noisy_mag, noisy_pha, noisy_com = mag_pha_stft(noisy_audio, self.n_fft, self.hop_size, self.win_size, self.compress_factor) #[1, n_fft/2+1, frames]

        return (clean_audio.squeeze(), clean_mag.squeeze(), clean_pha.squeeze(), clean_com.squeeze(), noisy_mag.squeeze(), noisy_pha.squeeze())

    def __len__(self):
        return len(self.audio_indexes)
