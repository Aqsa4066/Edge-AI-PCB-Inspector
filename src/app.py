import cv2
import numpy as np
import onnxruntime as ort

# 1. Define factory classes matching your dataset exactly
CLASSES = ['missing_hole', 'mouse_bite', 'open_circuit']
COLORS = [(0, 0, 255), (0, 165, 255), (255, 0, 0)] # Red, Orange, Blue for defects

def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    """Resizes and pads image to a square shape while maintaining aspect ratio."""
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)

def run_inspection(image_path, model_path="models/best.onnx", conf_threshold=0.4):
    # 2. Load the input image
    original_img = cv2.imread(image_path)
    if original_img is None:
        print(f"❌ Error: Could not find image at {image_path}")
        return

    # 3. Pre-process frame for ONNX (Resize, Transpose, Normalize)
    img, ratio, (dw, dh) = letterbox(original_img, (640, 640))
    blob = img.transpose(2, 0, 1)
    blob = np.expand_dims(blob, axis=0).astype(np.float32) / 255.0

    # 4. Initialize session and run inference
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: blob})[0]
    
    # YOLOv8 output structure is (1, 4 + num_classes, 8400 rows)
    predictions = np.squeeze(outputs).T
    
    boxes = []
    confidences = []
    class_ids = []

    # 5. Parse predictions array
    for pred in predictions:
        scores = pred[4:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]
        
        if confidence > conf_threshold:
            # Reconstruct original bounding box pixel scales
            xc, yc, w, h = pred[0], pred[1], pred[2], pred[3]
            x1 = int((xc - w/2 - dw) / ratio)
            y1 = int((yc - h/2 - dh) / ratio)
            x_w = int(w / ratio)
            y_h = int(h / ratio)
            
            boxes.append([x1, y1, x_w, y_h])
            confidences.append(float(confidence))
            class_ids.append(class_id)

    # 6. Apply Non-Maximum Suppression (NMS) to eliminate duplicate overlapping boxes
    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, 0.45)
    
    defect_counts = {cls: 0 for cls in CLASSES}
    
    # 7. Annotate frame and collect telemetry metrics
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            cls_id = class_ids[i]
            cls_name = CLASSES[cls_id]
            defect_counts[cls_name] += 1
            
            # Draw bbox and text
            cv2.rectangle(original_img, (x, y), (x + w, y + h), COLORS[cls_id], 2)
            label = f"{cls_name}: {confidences[i]:.2f}"
            cv2.putText(original_img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[cls_id], 2)

    # ==========================================
    # 🏭 FACTORY LOGIC / ALERT METRICS REPORT
    # ==========================================
    print("\n" + "="*40)
    print("🏭 MANUFACTURING LINE ANOMALY REPORT 🏭")
    print("="*40)
    total_defects = sum(defect_counts.values())
    
    if total_defects == 0:
        print("✅ STATUS: PASSED (No anomalies detected on line item.)")
    else:
        print("🚨 STATUS: FAILED (Defects detected! Alerting engineer...)")
        print("\nBreakdown of Detected Anomalies:")
        for defect, count in defect_counts.items():
            if count > 0:
                print(f"  • {defect}: {count} instance(s)")
                
    print("="*40)
    
    # Save the visual result back to disk
    output_filename = "output_inspection_result.jpg"
    cv2.imwrite(output_filename, original_img)
    print(f"💾 Annotated inspection image saved successfully as '{output_filename}'")

if __name__ == "__main__":
    # 1. 'test_pcb.jpg' is in the same folder as app.py, so it's just 'test_pcb.jpg'
    # 2. 'models/' is one level up, so we need '../' to step out of 'src'
    run_inspection(
        image_path="test_pcb.jpg", 
        model_path="../models/best.onnx"
    )