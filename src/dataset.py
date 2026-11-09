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
        
        # test mode
        if self.is_test:
            img_path = os.path.join(self.img_dir, 'validation', img_name)
        else:
            # training mode
            img_path = os.path.join(self.img_dir, 'training', img_name)
            if not os.path.exists(img_path):
                img_path = os.path.join(self.img_dir, 'validation', img_name)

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