import torch
import os

# Path — aapke VS Code screenshot ke hisaab se
model_path = "saved_models/saved_models/baselines/image_resnet50_best.pt"

# Check karo file exist karti hai ya nahi
if not os.path.exists(model_path):
    print(f"❌ File nahi mili: {model_path}")
    print("Current folder:", os.getcwd())
else:
    print(f"✅ File mil gayi: {model_path}")
    
    # Step 1: Load karo
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
    
    # Kya load hua, dekho
    print("Type:", type(checkpoint))
    
    if isinstance(checkpoint, dict):
        print("Keys:", checkpoint.keys())
    else:
        print("Model architecture:", checkpoint)