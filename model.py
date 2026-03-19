import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights
from torchvision import datasets
from torch.utils.data import DataLoader
import cv2
import os

def build_geoguessr_model(num_locations):
    # 1. Load the pre-trained EfficientNet model
    # We use DEFAULT weights to get the best pre-trained state
    weights = EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    
    # 2. Freeze the foundational layers
    # This prevents the core vision weights from being updated during training,
    # saving massive amounts of compute and preventing overfitting.
    for param in model.parameters():
        param.requires_grad = False
        
    # 3. Replace the classification head
    # EfficientNet's classifier is a sequential block. The final linear layer is at index 1.
    # We find the number of input features to that final layer, and replace it 
    # with a new layer that outputs our specific number of geographic locations.
    num_features = model.classifier[1].in_features
    
    # By default, a newly created layer has requires_grad=True, 
    # so only this specific layer will learn from your dataset.
    model.classifier[1] = nn.Linear(num_features, num_locations)
    
    return model, weights.transforms()

# categorizing 15 different countries/regions
NUM_CLASSES = 15 

# Initialize the model
geo_model, image_transforms = build_geoguessr_model(NUM_CLASSES)

print(f"Model built! Expecting {NUM_CLASSES} output classes.")

# Move the model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
geo_model = geo_model.to(device)
print(f"Model loaded onto: {device}")


# # 1. Point ImageFolder to your master directories (remember to pass your image_transforms!)
# train_dataset = datasets.ImageFolder(root='geoguessr_dataset/train', transform=image_transforms)
# val_dataset = datasets.ImageFolder(root='geoguessr_dataset/val', transform=image_transforms)

# # PyTorch automatically creates a dictionary mapping your folder names to integers
# print(train_dataset.class_to_idx) 
# # Output: {'australia': 0, 'colombia': 1, 'senegal': 2}

# # 2. Wrap them in DataLoaders to feed the neural network in batches (e.g., 32 images at a time)
# train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
# val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)


def extract_frames(video_path, output_folder, file_prefix, extract_every_x_seconds=2):
    """
    Opens a video file and saves frames to the output folder at a set interval.
    """
    # 1. Verify the video file exists
    if not os.path.exists(video_path):
        print(f"Error: Could not find video at {video_path}")
        return

    # 2. Create the destination folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # 3. Load the video using OpenCV
    cap = cv2.VideoCapture(video_path)
    
    # Get the frames per second (fps) of the video
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Calculate how many frames to skip to hit our target interval
    frame_interval = int(fps * extract_every_x_seconds)
    
    frame_count = 0
    saved_count = 0

    print(f"Processing '{video_path}' -> Extracting 1 frame every {extract_every_x_seconds} seconds...")

    while True:
        # Read the next frame
        success, frame = cap.read()
        
        # If we reach the end of the video, break the loop
        if not success:
            break
            
        # Only save the frame if it matches our interval
        if frame_count % frame_interval == 0:
            # Format the filename with leading zeros (e.g., col_vid1_0001.jpg)
            filename = f"{file_prefix}_{saved_count:04d}.jpg"
            output_path = os.path.join(output_folder, filename)
            
            # Save the image to the drive
            cv2.imwrite(output_path, frame)
            saved_count += 1
            
        frame_count += 1

    # Clean up
    cap.release()
    print(f"Done! Saved {saved_count} frames to {output_folder}\n")


if __name__ == "__main__":
    

    # 1. Processing Brazil Training Data (Video 1)
    extract_frames(
        video_path="raw_videos/brazil_vid_1.mp4",
        output_folder="geoguessr_dataset/train/brazil",
        file_prefix="bra_vid1",
        extract_every_x_seconds=2
    )

    # 2. Processing Brazil Validation Data (Video 2 - completely separate drive!)
    extract_frames(
        video_path="raw_videos/brazil_vid_2.mp4",
        output_folder="geoguessr_dataset/val/brazil",
        file_prefix="bra_vid2",
        extract_every_x_seconds=2
    )
