import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):

    def __init__(self, num_classes, n_mels=128, hop_length=512):
        super().__init__()
        # Calcula o número de 'frames' de tempo baseado nos parâmetros
        num_time_frames = (16000 // hop_length) + 1

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        self.flatten = nn.Flatten()

        # Cria uma entrada fictícia para determinar o tamanho da camada linear
        dummy_input = torch.randn(1, 1, n_mels, num_time_frames)
        linear_input_size = self.flatten(self.conv_layers(dummy_input)).shape[1]

        self.linear_layers = nn.Sequential(
            nn.Linear(linear_input_size, 128), nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.conv_layers(x)
        x = self.flatten(x)
        return self.linear_layers(x)


def preprocess_audio(waveform, transform, target_len=16000):

    if waveform.shape[1] < target_len:
        waveform = F.pad(waveform, (0, target_len - waveform.shape[1]))
    else:
        waveform = waveform[:, :target_len]
    mel_spectrogram = transform(waveform)
    return mel_spectrogram


