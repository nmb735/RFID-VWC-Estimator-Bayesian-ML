# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Converts the saved and trained PyTorch model to ONNX format for efficient deployment on the Raspberry Pi.                           #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import torch        # PyTorch for model handling and conversion.                                                                      #
import json         # JSON operations.                                                                                                # 
import os           # File operations.                                                                                                #
import numpy as np  # Numerical and array operations.                                                                                 #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------------ CONSTANTS ------------------------------------------------------------ #
MODEL_PATH  = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/distance_net.pt"      # Path to the saved PyTorch model.        #
OUTPUT_PATH = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/distance_net.onnx"    # Path to save the ONNX model.            #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- NN ARCHITECTURE --------------------------------------------------------- #
class PPE_NN(torch.nn.Module):
    """
    Physics-aware Neural Network for Distance Estimation.
    Architecture from ppe_nn_distance.py lines 219-231
    """
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 8),
            torch.nn.ReLU(),
            torch.nn.Linear(8, 1)
        )
    
    def forward(self, x):
        return self.net(x)
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- MAIN FUNCTION ---------------------------------------------------------- #
def main():
    print("="*70)
    print("Converting PyTorch model to ONNX for Raspberry Pi")
    print("="*70)
    
    # Load checkpoint
    model_path = MODEL_PATH
    print(f"\n[1/4] Loading PyTorch model from {model_path}...")
    
    checkpoint = torch.load(model_path, weights_only=False)
    
    # Extract components
    input_dim = len(checkpoint['feature_cols'])
    print(f"[2/4] Model info:")
    print(f"  - Input features: {input_dim}")
    print(f"  - Feature columns: {len(checkpoint['feature_cols'])}")
    
    # Initialize model
    model = PPE_NN(input_dim)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, input_dim)
    
    # Export to ONNX
    output_path = OUTPUT_PATH
    print(f"[3/4] Exporting to ONNX: {output_path}...")
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    
    # Save metadata with proper formatting
    print(f"[4/4] Saving metadata...")
    
    # Convert numpy arrays in scaler to lists for JSON serialization
    scaler = checkpoint['scaler']
    scaler_json = {
        'mean': scaler['mean'].flatten().tolist() if hasattr(scaler['mean'], 'tolist') else scaler['mean'].tolist(),
        'std': scaler['std'].flatten().tolist() if hasattr(scaler['std'], 'tolist') else scaler['std'].tolist(),
        'log_offset': float(scaler['log_offset'])
    }
    
    metadata = {
        'feature_cols': checkpoint['feature_cols'],
        'scaler': scaler_json,
        'model_info': {
            'input_dim': input_dim,
            'architecture': '16-8-1',
            'activation': 'ReLU',
            'output': 'log(distance + offset)'
        }
    }
    
    metadata_path = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/distance_net_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Verify
    print("\n" + "="*70)
    print("CONVERSION COMPLETE")
    print("="*70)
    print(f"PyTorch model size: {os.path.getsize(model_path) / 1024:.1f} KB")
    print(f"ONNX model size:    {os.path.getsize(output_path) / 1024:.1f} KB")
    print(f"Metadata saved to:  {metadata_path}")
    print("\nNext steps:")
    print("  1. Copy distance_net.onnx to Raspberry Pi")
    print("  2. Copy distance_net_metadata.json to Raspberry Pi")
    print("  3. Update main_frontend.py with correct feature engineering")
    print("="*70)
# =================================================================================================================================== #


if __name__ == "__main__":
    main()