import torch

print(f"Versão do PyTorch: {torch.__version__}")
print(f"CUDA está disponível? {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"Versão do CUDA do PyTorch: {torch.version.cuda}")
    print(f"ID da GPU atual: {torch.cuda.current_device()}")
    print(f"Nome da GPU atual: {torch.cuda.get_device_name(torch.cuda.current_device())}")