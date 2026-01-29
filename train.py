# train.py
import os
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from model import SmallCNN
import torch.nn as nn
import torch.optim as optim

DATA = 'data'
EPOCHS = 5
BATCH = 64

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

if __name__ == '__main__':
    ds = ImageFolder(DATA, transform=transform)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SmallCNN(n_classes=len(ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
        model.train()
        tot_loss=0
        correct=0; total=0
        for x,y in loader:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out,y)
            loss.backward(); opt.step()
            tot_loss += loss.item()
            preds = out.argmax(dim=1)
            correct += (preds==y).sum().item(); total += y.size(0)
        print(f'Epoch {epoch+1}/{EPOCHS} loss={tot_loss/len(loader):.4f} acc={correct/total:.3f}')
    os.makedirs('checkpoints', exist_ok=True)
    torch.save({'model':model.state_dict(), 'classes': ds.classes}, 'checkpoints/shape_cnn.pt')
    print('Saved checkpoint to checkpoints/shape_cnn.pt')
