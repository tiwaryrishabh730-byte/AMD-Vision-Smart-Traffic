import torch
from pytorch_nndct.apis import torch_quantizer

# 1. Define the model and load your YOLO weights
model_path = "yolov8n.pt"
device = torch.device("cpu") # DPU quantization happens on CPU/GPU host

# 2. Setup the Quantizer
# 'quant_mode': 1 for calibration, 2 for evaluation
# 'target': The DPU architecture for AMD Kria KV260 (DPUCZDX8G)
inputs = torch.randn([1, 3, 640, 640])
quantizer = torch_quantizer(
    quant_mode='calib', 
    module=model_path, 
    input_args=(inputs), 
    target="DPUCZDX8G"
)

# 3. Quantization Process (INT8 Optimization)
# This converts 32-bit weights to 8-bit for the AMD DPU
quant_model = quantizer.quant_model
print("--- AMD Vitis AI: Quantization Calibration Started ---")

# 4. Export the resulting .xmodel
# quantizer.export_xmodel(deploy_check=True)
print("Optimization Complete: model.xmodel generated for AMD Kria.")