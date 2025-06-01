import torch
import torch.nn as nn
import torch.nn.functional as F
from qib_utils import apply_qib_to_image
from tqdm import tqdm

class QIBNetDualBranch(nn.Module):
    def __init__(self, device, max_digits_2i=8, max_digits_half=16):
        super(QIBNetDualBranch, self).__init__()
        self.device = device
        self.max_digits_2i = max_digits_2i
        self.max_digits_half = max_digits_half
        channels_2i = 3 * max_digits_2i * 4
        channels_half = 3 * max_digits_half * 4

        self.attn_2i = nn.Parameter(torch.ones(max_digits_2i))
        self.attn_half = nn.Parameter(torch.ones(max_digits_half))

        self.conv1_2i = nn.Conv2d(channels_2i, 32, kernel_size=3, padding=1).to(device)
        self.conv2_2i = nn.Conv2d(32, 64, kernel_size=3, padding=1).to(device)
        self.conv3_2i = nn.Conv2d(64, 128, kernel_size=3, padding=1).to(device)

        self.conv1_half = nn.Conv2d(channels_half, 32, kernel_size=3, padding=1).to(device)
        self.conv2_half = nn.Conv2d(32, 64, kernel_size=3, padding=1).to(device)
        self.conv3_half = nn.Conv2d(64, 128, kernel_size=3, padding=1).to(device)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        # Only two branches: x2i and xhalf, each ending with 128 channels → 128×2
        # Input: 2 branches × 128 channels × 16×16 spatial
        self.fc1 = nn.Linear(2 * 128 * 16 * 16, 256).to(device)
        self.fc2 = nn.Linear(256, 2).to(device)

    def apply_attention(self, x, attn, max_digits):
        B, C4, H, W = x.shape
        C = C4 // (max_digits * 4)
        x = x.view(B, C, max_digits, 4, H, W)
        x = x * attn.to(x.device).view(1, 1, max_digits, 1, 1, 1)
        return x.view(B, C * max_digits * 4, H, W)

    def forward(self, x):
        x = x.to(self.device)

        x2i = apply_qib_to_image(x, max_digits=self.max_digits_2i, inverse=False, red_masked=True).to(self.device)
        xhalf = apply_qib_to_image(x, max_digits=self.max_digits_half, inverse=True, red_masked=True).to(self.device)

        x2i = self.apply_attention(x2i, F.softmax(self.attn_2i, dim=0), self.max_digits_2i)
        xhalf = self.apply_attention(xhalf, F.softmax(self.attn_half, dim=0), self.max_digits_half)

        x2i = F.relu(self.conv1_2i(x2i))
        x2i = self.pool(x2i)
        x2i = self.dropout(x2i)
        x2i = F.relu(self.conv2_2i(x2i))
        x2i = self.pool(x2i)
        x2i = self.dropout(x2i)
        x2i = F.relu(self.conv3_2i(x2i))
        x2i = self.pool(x2i)
        x2i = self.dropout(x2i)

        xhalf = F.relu(self.conv1_half(xhalf))
        xhalf = self.pool(xhalf)
        xhalf = self.dropout(xhalf)
        xhalf = F.relu(self.conv2_half(xhalf))
        xhalf = self.pool(xhalf)
        xhalf = self.dropout(xhalf)
        xhalf = F.relu(self.conv3_half(xhalf))
        xhalf = self.pool(xhalf)
        xhalf = self.dropout(xhalf)

        x = torch.cat([x2i, xhalf], dim=1)
        x = x.reshape(x.size(0), -1).to(self.device)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


def train_qib_model(model, train_loader, optimizer, epoch, device):
    model.train()
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    running_loss = 0.0

    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item()
        avg_loss = running_loss / (batch_idx + 1)
        pbar.set_postfix({'loss': f'{avg_loss:.4f}'})


def test_qib_model(model, test_loader, device):
    model.eval()
    test_loss = 0
    correct = 0
    pbar = tqdm(test_loader, desc='Testing')

    with torch.no_grad():
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            accuracy = 100. * correct / len(test_loader.dataset)
            pbar.set_postfix({'accuracy': f'{accuracy:.2f}%'})

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)
    print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n')
    return test_loss
