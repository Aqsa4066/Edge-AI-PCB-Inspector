import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
import time

# ==========================================
# 1. GLOBAL SETTINGS & STREAMLIT PAGE SETUP
# ==========================================
st.set_page_config(page_title="Edge AI Manufacturing Inspector", layout="centered")

CLASSES = ['missing_hole', 'mouse_bite', 'open_circuit']
COLORS = [(255, 0, 0), (255, 165, 0), (0, 0, 255)] 

# ==========================================
# 2. BULLETPROOF MODEL INITIALIZATION + THREAD FIX
# ==========================================
if "onnx_session" not in st.session_state:
    print("🚀 HARD LOADING ONNX GRAPH DIRECTLY INTO RAM STATE...")
    
    # Create an ONNX Runtime session options object
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # Limits internal parallel matrix math threads
    opts.inter_op_num_threads = 1  # Limits concurrent subgraph execution threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL # Prevents CPU traffic jams
    
    # Initialize the session with our optimization options
    st.session_state.onnx_session = ort.InferenceSession(
        "../models/best.onnx", 
        sess_options=opts,
        providers=['CPUExecutionProvider']
    )

# Grab the permanent session reference
GLOBAL_SESSION = st.session_state.onnx_session

# ==========================================
# 3. IMAGE PREPROCESSING HELPERS
# ==========================================
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    shape = im.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2; dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)

# ==========================================
# 4. WEB UI LAYOUT
# ==========================================
st.title("🏭 Industrial Edge AI Anomaly Inspector")
st.write("Upload an image from the conveyor line to run zero-latency local ONNX defect verification.")

# File Uploader component
uploaded_file = st.file_uploader("Choose a PCB circuit board image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Image IO and matrix prep (Run OUTSIDE the timer block)
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    original_img = cv2.imdecode(file_bytes, 1)
    display_img = original_img.copy()
    
    img, ratio, (dw, dh) = letterbox(original_img, (640, 640))
    blob = img.transpose(2, 0, 1)
    blob = np.expand_dims(blob, axis=0).astype(np.float32) / 255.0

    # 2. Extract input property names
    input_name = GLOBAL_SESSION.get_inputs()[0].name

    # ==========================================
    # 🎯 START TARGETED EDGE TIMER HERE
    # ==========================================
    start_time = time.time()
    
    # Run ONLY the compiled mathematical forward pass graph
    outputs = GLOBAL_SESSION.run(None, {input_name: blob})[0]
    
    inference_ms = (time.time() - start_time) * 1000
    # ==========================================
    # 🎯 END TARGETED EDGE TIMER HERE
    # ------------------------------------------

    # Parse predictions
    predictions = np.squeeze(outputs).T
    boxes, confidences, class_ids = [], [], []

    for pred in predictions:
        scores = pred[4:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]
        if confidence > 0.4:
            xc, yc, w, h = pred[0], pred[1], pred[2], pred[3]
            x1 = int((xc - w/2 - dw) / ratio)
            y1 = int((yc - h/2 - dh) / ratio)
            x_w = int(w / ratio)
            y_h = int(h / ratio)
            boxes.append([x1, y1, x_w, y_h])
            confidences.append(float(confidence))
            class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.40, 0.45)
    defect_counts = {cls: 0 for cls in CLASSES}

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            cls_id = class_ids[i]
            cls_name = CLASSES[cls_id]
            defect_counts[cls_name] += 1
            
            cv2.rectangle(display_img, (x, y), (x + w, y + h), COLORS[cls_id][::-1], 4)
            cv2.putText(display_img, f"{cls_name}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLORS[cls_id][::-1], 3)

    # UI Analytics Layout
    total_defects = sum(defect_counts.values())
    st.markdown("---")
    
    if total_defects == 0:
        st.success("✅ SYSTEM EVALUATION: PASSED (No anomalies flagged on the component.)")
    else:
        st.error(f"🚨 SYSTEM EVALUATION: FAILED ({total_defects} manufacturing anomalies identified.)")

    # Metrics layout blocks
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Edge Inference Speed", value=f"{inference_ms:.2f} ms")
    with col2:
        st.metric(label="Total Anomalies Blocked", value=total_defects)

    # Image grids
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.subheader("Original Image Feed")
        st.image(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col_img2:
        st.subheader("AI Visual Inspection")
        st.image(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB), use_container_width=True)

    # Anomaly breakdown panel
    if total_defects > 0:
        st.subheader("Inspection Telemetry Breakdown")
        for defect, count in defect_counts.items():
            if count > 0:
                st.warning(f"⚠️ **{defect.replace('_', ' ').title()}**: detected {count} point(s) on substrate.")