import torch
import torchaudio
import json
from utils import SimpleCNN, preprocess_audio

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #carrega os labels (classes)
    print("carregando os labels")
    try:
        with open('labels.json', 'r') as f:
            index_to_label_str_keys = json.load(f)
            index_to_label = {int(k): v for k, v in index_to_label_str_keys.items()}
        num_classes = len(index_to_label)
        print("labels carregados com sucesso")
    except FileNotFoundError:
        print("\nERRO: labels não encontrado")
        exit()

    # carregando modelo treinado
    print("carregando best_model")
    n_mels = 128
    hop_length = 512
    model = SimpleCNN(num_classes, n_mels, hop_length).to(device)
    model.load_state_dict(torch.load('best_model.pth'))
    model.eval()
    print("Modelo carregado")

    # --- Passo 4: Preparar a Transformação de Áudio ---
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=1024, hop_length=hop_length, n_mels=n_mels
    ).to(device)

    # fazer a previsão com base na entrada abaixo
    TEST_AUDIO = r"C:\Users\2edua\Documents\Audacity\teste-bed-2.mp3"

    try:
        waveform, sample_rate = torchaudio.load(TEST_AUDIO)
        waveform = waveform.to(device)

        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000).to(device)
            waveform = resampler(waveform)

        # Passamos a transformação como argumento
        mel_spec = preprocess_audio(waveform, mel_transform)
        mel_spec = mel_spec.unsqueeze(0)

        with torch.no_grad():
            prediction_logits = model(mel_spec)
            predicted_index = torch.argmax(prediction_logits, dim=1).item()
            predicted_word = index_to_label[predicted_index]

            print("-" * 30)
            print(f"Teste: {TEST_AUDIO}")
            print(f"Palavra Prevista: >>> {predicted_word.upper()} <<<")
            print("-" * 30)
    except Exception as e:
        print(f"Ocorreu um erro inesperado: {e}")

