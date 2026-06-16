import time
import numpy as np
import cv2
from ultralytics import YOLO
import onnxruntime as ort

# 1. Create a dummy frame mimicking a factory camera stream (640x640 RGB)
dummy_frame = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

# ==========================================
# BENCHMARK 1: Native PyTorch Model (.pt)
# ==========================================
print("🔄 Testing Native PyTorch Model...")
pt_model = YOLO("models/best.pt")

# Warm-up pass
_ = pt_model(dummy_frame, verbose=False)

start_time = time.time()
for _ in range(100):
    pt_model(dummy_frame, verbose=False)
pt_latency = (time.time() - start_time) / 100 * 1000  # Convert to milliseconds

print(f"⏱️ PyTorch Average Latency: {pt_latency:.2f} ms")


# ==========================================
# BENCHMARK 2: Optimized ONNX Runtime (.onnx)
# ==========================================
print("\n🔄 Testing Optimized ONNX Runtime...")
# Load using lightweight onnxruntime targeting the CPU
providers = ['CPUExecutionProvider']
ort_session = ort.InferenceSession("models/best.onnx", providers=providers)

# Prepare input data shape expected by ONNX (Batch, Channels, Height, Width) normalized to 0-1
input_blob = cv2.resize(dummy_frame, (640, 640))
input_blob = input_blob.transpose(2, 0, 1)  # HWC to CHW
input_blob = np.expand_dims(input_blob, axis=0).astype(np.float32) / 255.0

# Get input layer name
input_name = ort_session.get_inputs()[0].name

# Warm-up pass
_ = ort_session.run(None, {input_name: input_blob})

start_time = time.time()
for _ in range(100):
    ort_session.run(None, {input_name: input_blob})
onnx_latency = (time.time() - start_time) / 100 * 1000  # Convert to milliseconds

print(f"⏱️ ONNX Average Latency: {onnx_latency:.2f} ms")

# ==========================================
# FINAL RESULTS
# ==========================================
speedup = (pt_latency - onnx_latency) / pt_latency * 100
print(f"\n🚀 Optimization Result: Performance improved by {speedup:.1f}%!")