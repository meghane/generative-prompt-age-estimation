import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import timm
from tqdm import tqdm

from dataset import GenAIAgeDataset, get_transforms

def train_model(data_dir, epochs=15, batch_size=32, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load training CSV and split into train and validation sets
    train_csv = os.path.join(data_dir, 'training.csv')
    img_dir = os.path.join(data_dir, 'images', 'training')
    
    df = pd.read_csv(train_csv)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Save temporary split CSVs so GenAIAgeDataset works seamlessly
    os.makedirs('outputs', exist_ok=True)
    train_split_path = 'outputs/train_split.csv'
    val_split_path = 'outputs/val_split.csv'
    train_df.to_csv(train_split_path, index=False)
    val_df.to_csv(val_split_path, index=False)

    transform = get_transforms()
    train_dataset = GenAIAgeDataset(csv_file=train_split_path, img_dir=img_dir, transform=transform)
    val_dataset = GenAIAgeDataset(csv_file=val_split_path, img_dir=img_dir, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # model (using timm with EfficientNet-B2)
    model = timm.create_model('efficientnet_b2', pretrained=True, num_classes=1)
    model.to(device)

    # loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_model_path = 'outputs/best_model_b2.pth'

    # training loop with validation and early stopping
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        train_loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}] Train")
        for images, ages in train_loop:
            images = images.to(device)
            ages = ages.to(device).unsqueeze(1)  # shape: [batch_size, 1]

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, ages)
            
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            train_loop.set_postfix(loss=loss.item())

        epoch_loss = running_loss / len(train_dataset)
        epoch_rmse = epoch_loss ** 0.5

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, ages in val_loader:
                images = images.to(device)
                ages = ages.to(device).unsqueeze(1)

                outputs = model(images)
                loss = criterion(outputs, ages)
                val_loss += loss.item() * images.size(0)

        val_epoch_loss = val_loss / len(val_dataset)
        val_epoch_rmse = val_epoch_loss ** 0.5

        print(f"Epoch [{epoch+1}/{epochs}] - Train RMSE: {epoch_rmse:.4f} | Val RMSE: {val_epoch_rmse:.4f}")

        # save checkpoint only when validation loss hits a new low
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Validation loss improved. Saved best model to {best_model_path}")

    print(f"Training complete! Best Validation RMSE: {best_val_loss**0.5:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data', help='Path to data directory')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()

    train_model(args.data_dir, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)