import torch


def ifft(x, norm="ortho"):
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    x = torch.fft.ifft2(x, dim=(-2, -1), norm=norm)
    x = torch.fft.fftshift(x, dim=(-2, -1))
    return x


# Centered, orthogonal fft in torch >= 1.7
def fft(x, norm="ortho"):
    x = torch.fft.fftshift(x, dim=(-2, -1))
    x = torch.fft.fft2(x, dim=(-2, -1), norm=norm)
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    return x
