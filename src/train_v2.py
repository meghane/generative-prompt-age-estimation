import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import timm
from tqdm import tqdm

from dataset import GenAIAgeDataset, get_transforms

def train_model(data_dir, epochs=15, batch_size=32, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # dataset and data loader
    train_csv = os.path.join(data_dir, 'training.csv')
    img_dir = os.path.join(data_dir, 'images', 'training')
    
    transform = get_transforms()
    dataset = GenAIAgeDataset(csv_file=train_csv, img_dir=img_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    # model (using timm with EfficientNet-B2)
    model = timm.create_model('efficientnet_b2', pretrained=True, num_classes=1)
    model.to(device)

    # loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # training loop
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for images, ages in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            images = images.to(device)
            ages = ages.to(device).unsqueeze(1)  # shape: [batch_size, 1]

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, ages)
            
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(dataset)
        epoch_rmse = epoch_loss ** 0.5
        print(f"Epoch [{epoch+1}/{epochs}] - Loss (MSE): {epoch_loss:.4f} RMSE: {epoch_rmse:.4f}")

    # saving trained model weights to a separate b2 path
    os.makedirs('outputs', exist_ok=True)
    torch.save(model.state_dict(), 'outputs/best_model_b2.pth')
    print("Model saved to outputs/best_model_b2.pth")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data', help='Path to data directory')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    train_model(args.data_dir, epochs=args.epochs, batch_size=args.batch_size)