import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class GenAIAgeDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, is_test=False):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.iloc[idx]['Image']
        
        # Search recursively through all subfolders in data/images/ to find the file
        img_path = None
        for root, dirs, files in os.walk(self.img_dir):
            if img_name in files:
                img_path = os.path.join(root, img_name)
                break
                
        # If the image file is missing completely from disk, handle it gracefully
        if img_path is None or not os.path.exists(img_path):
            if self.is_test:
                # Generate a blank placeholder image so inference doesn't crash on missing files
                image = Image.new('RGB', (224, 224), color=128)
            else:
                raise FileNotFoundError(f"Could not find training image {img_name} inside {self.img_dir}")
        else:
            image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        if self.is_test:
            return image, img_name
        else:
            age = float(self.df.iloc[idx]['Age'])
            return image, torch.tensor(age, dtype=torch.float32)

# standard image transformations
def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])