import os
import torch
from monai.transforms import (
    Compose,
    LoadImage,
    EnsureChannelFirst,
    ScaleIntensity,
    Resize
)
from monai.networks.nets import DenseNet121
from monai.apps import download_and_extract

class MedicalVisionModule:
    def __init__(self, data_dir="./data/mednist", model_weights_path=None):
        self.data_dir = data_dir
        # Auto-detect hardware acceleration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # MedNIST specific classes
        self.class_names = ['AbdomenCT', 'BreastMRI', 'CXR', 'ChestCT', 'Hand', 'HeadCT']
        
        # 1. Medical Image Preprocessing Pipeline
        self.transforms = Compose([
            LoadImage(image_only=True),
            EnsureChannelFirst(),
            ScaleIntensity(),       # Normalizes pixel intensities across different scan types
            Resize((64, 64))        # MedNIST standard size
        ])
        
        # 2. CNN Backbone (DenseNet121 is highly robust for medical feature extraction)
        self.model = DenseNet121(
            spatial_dims=2, 
            in_channels=1,          # Grayscale medical images
            out_channels=len(self.class_names)
        ).to(self.device)
        
        # Load pre-trained weights if provided
        if model_weights_path and os.path.exists(model_weights_path):
            self.model.load_state_dict(torch.load(model_weights_path, map_location=self.device))
            print(f"[INFO] Loaded model weights from {model_weights_path}")
        else:
            print("[WARN] Model initialized with random weights. Training required for accurate triage.")
            
        self.model.eval()

    def download_dataset(self):
        """Fetches the MedNIST dataset locally for training/testing."""
        resource = "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/MedNIST.tar.gz"
        md5 = "0bc7306e7427e00ad1c5526a6677552d"
        compressed_file = os.path.join(self.data_dir, "MedNIST.tar.gz")
        
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            
        if not os.path.exists(os.path.join(self.data_dir, "MedNIST")):
            print("[INFO] Downloading MedNIST Dataset (approx 60MB)...")
            download_and_extract(resource, compressed_file, self.data_dir, md5)
            print("[INFO] Download and extraction complete.")
        else:
            print("[INFO] MedNIST dataset already found locally.")

    def extract_finding(self, image_path):
        """
        Runs inference on a single image.
        Returns a structured dictionary to feed into the RAG/Retrieval pipeline.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at {image_path}")

        # Apply transforms and add batch dimension: [C, H, W] -> [1, C, H, W]
        img_tensor = self.transforms(image_path).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
            
        # Extract the highest confidence prediction
        top_prob, top_class_idx = torch.max(probabilities, dim=0)
        finding_label = self.class_names[top_class_idx.item()]
        
        return {
            "modality_finding": finding_label,
            "confidence_score": round(top_prob.item(), 4),
        }

if __name__ == "__main__":
    # Quick sanity check
    vision = MedicalVisionModule()
    vision.download_dataset()
    print("[INFO] Vision Module ready.")