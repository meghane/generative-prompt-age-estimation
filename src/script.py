import os
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import timm
from tqdm import tqdm

from dataset import GenAIAgeDataset, get_transforms

def generate_submission(data_dir, model_path='outputs/best_model.pth', batch_size=32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device for inference: {device}")

    # test dataset
    test_csv = os.path.join(data_dir, 'test.csv')
    img_dir = os.path.join(data_dir, 'images')

    transform = get_transforms()
    test_dataset = GenAIAgeDataset(csv_file=test_csv, img_dir=img_dir, transform=transform, is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # load trained model (outputs folder)
    model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # run script
    image_names = []
    predicted_ages = []

    with torch.no_grad():
        for images, img_names in tqdm(test_loader, desc="Generating Predictions"):
            images = images.to(device)
            outputs = model(images)
            
            # flatten and convert to list
            preds = outputs.squeeze(1).cpu().numpy()
            
            image_names.extend(img_names)
            predicted_ages.extend(preds)

    # create submission
    submission_df = pd.DataFrame({
        'Image': image_names,
        'Age': predicted_ages
    })

    # save submission
    os.makedirs('submissions', exist_ok=True)
    output_path = 'submissions/submission.csv'
    submission_df.to_csv(output_path, index=False)
    print(f"Submission successfully saved to {output_path}!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data', help='Path to data directory')
    parser.add_argument('--model_path', type=str, default='outputs/best_model.pth', help='Path to saved model weights')
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    generate_submission(args.data_dir, model_path=args.model_path, batch_size=args.batch_size)