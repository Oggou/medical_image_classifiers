import torch
import torch.nn.functional as F
import numpy as np

# === Hanning Window FFT ===
def fft_hanning_window(x):
    B, C, H, W = x.shape
    window = torch.hann_window(H).to(x.device).unsqueeze(1) * torch.hann_window(W).to(x.device).unsqueeze(0)
    window = window.expand(C, H, W)
    return x * window.unsqueeze(0)

# === Quarter Imaginary Base Encoder ===
def encode_qib(img_fft, max_digits=8, inverse=False):
    B, C, H, W = img_fft.shape
    img_fft = img_fft[:, 0, :, :]  # Use single FFT channel
    flattened = img_fft.view(B, -1)
    complex_base = 0.5j if inverse else 2j

    encoded_digits = []
    for b in range(B):
        num = flattened[b]
        digits = []
        for _ in range(max_digits):
            re = num.real
            digit = torch.remainder(torch.round(re), 4)
            digits.append(F.one_hot(digit.long(), num_classes=4).float())
            num = (num - digit) / complex_base
        digits = torch.stack(digits, dim=1)
        encoded_digits.append(digits)

    encoded = torch.stack(encoded_digits, dim=0)
    encoded = encoded.view(B, -1, max_digits, 4).permute(0, 2, 3, 1)  # (B, max_digits, 4, H*W)
    encoded = encoded.reshape(B, max_digits * 4, H, W)
    encoded = encoded.repeat(1, 3, 1, 1)
    return encoded

# === QIB Utility ===
def apply_qib_to_image(x, max_digits=8, inverse=False, red_masked=False):
    x = x.to(torch.float32)
    x = fft_hanning_window(x)
    x_fft = torch.fft.fft2(x[:, 0, :, :].to(torch.complex64)).unsqueeze(1).repeat(1, 3, 1, 1)
    encoded = encode_qib(x_fft, max_digits=max_digits, inverse=inverse)
    return encoded.float()

