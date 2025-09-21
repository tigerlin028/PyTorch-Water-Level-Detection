import sys
import onnxruntime
import numpy as np
import cv2
import torch
from torchvision.ops import nms
import argparse

# Parse command line arguments
parser = argparse.ArgumentParser(description='Run ONNX model inference on video')
parser.add_argument('--model', type=str, required=True, help='Path to ONNX model file')
parser.add_argument('--label', type=str, required=True, help='Path to label file')
parser.add_argument('--video', type=str, required=True, help='Path to input video file')
args = parser.parse_args()

onnx_path = args.model
label_path = args.label
video_path = args.video

# Load labels
class_names = [name.strip() for name in open(label_path).readlines()]
num_classes = len(class_names)

# MobileNetV2 SSD config values (matching the training)
image_mean = np.array([127, 127, 127])  # RGB layout
image_std = 128.0

# Load ONNX model
session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
print(f"Model input name: {input_name}")

# Setup video I/O
cap = cv2.VideoCapture(video_path)
width, height = int(cap.get(3)), int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
output_path = video_path.rsplit('.', 1)[0] + '_onnx_output.mp4'
out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

# Detection parameters (matching PyTorch predictor defaults)
prob_threshold = 0.4
iou_threshold = 0.45
candidate_size = 200
top_k = 10

print(f"Processing video: {video_path}")
print(f"Video properties: {width}x{height}, {fps:.2f} FPS, {total_frames} frames")
print(f"Model classes: {class_names}")
print(f"Output will be saved to: {output_path}")

frame_count = 0
detection_count = 0

def apply_per_class_nms(scores, boxes, prob_threshold, iou_threshold, candidate_size, top_k):
    picked_box_probs = []
    picked_labels = []
    
    for class_index in range(1, scores.size(1)):
        probs = scores[:, class_index]
        mask = probs > prob_threshold
        probs = probs[mask]
        
        if probs.size(0) == 0:
            continue
            
        subset_boxes = boxes[mask, :]
        keep_indices = nms(subset_boxes, probs, iou_threshold)
        
        if len(keep_indices) > candidate_size:
            sorted_indices = torch.argsort(probs[keep_indices], descending=True)
            keep_indices = keep_indices[sorted_indices[:candidate_size]]
        
        if len(keep_indices) > 0:
            kept_boxes = subset_boxes[keep_indices]
            kept_probs = probs[keep_indices]
            box_probs = torch.cat([kept_boxes, kept_probs.reshape(-1, 1)], dim=1)
            picked_box_probs.append(box_probs)
            picked_labels.extend([class_index] * box_probs.size(0))
    
    if not picked_box_probs:
        return torch.tensor([]), torch.tensor([]), torch.tensor([])
    
    picked_box_probs = torch.cat(picked_box_probs)
    
    if top_k > 0 and picked_box_probs.size(0) > top_k:
        sorted_indices = torch.argsort(picked_box_probs[:, 4], descending=True)
        top_indices = sorted_indices[:top_k]
        picked_box_probs = picked_box_probs[top_indices]
        picked_labels = [picked_labels[i] for i in top_indices]
    
    return picked_box_probs[:, :4], torch.tensor(picked_labels), picked_box_probs[:, 4]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    orig = frame.copy()
    
    image = cv2.resize(frame, (300, 300))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    image -= image_mean
    image /= image_std
    image = np.transpose(image, (2, 0, 1))[None, :]

    scores, boxes = session.run(None, {input_name: image})
    scores = torch.tensor(scores[0])
    boxes = torch.tensor(boxes[0])

    filtered_boxes, filtered_labels, filtered_scores = apply_per_class_nms(
        scores, boxes, prob_threshold, iou_threshold, candidate_size, top_k)

    if len(filtered_scores) > 0:
        # Select the single highest-confidence detection
        top_idx = torch.argmax(filtered_scores)
        box = filtered_boxes[top_idx].numpy()
        score = filtered_scores[top_idx].item()
        label_idx = filtered_labels[top_idx].item()

        label = class_names[label_idx] if label_idx < len(class_names) else f"Class_{label_idx}"

        # Convert normalized coordinates to pixel coordinates
        x1 = int(box[0] * width)
        y1 = int(box[1] * height)
        x2 = int(box[2] * width)
        y2 = int(box[3] * height)

        # Ensure coordinates are within image bounds
        x1, x2 = max(0, x1), min(width - 1, x2)
        y1, y2 = max(0, y1), min(height - 1, y2)

        if x2 > x1 and y2 > y1:
            cv2.rectangle(orig, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label_text = f"{label} {score:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(orig,
                          (x1, y1 - text_height - 10),
                          (x1 + text_width, y1),
                          (0, 255, 0), -1)
            cv2.putText(orig, label_text, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            detection_count += 1

    out.write(orig)
    
    if frame_count % 30 == 0:
        print(f"Processed {frame_count}/{total_frames} frames...")

cap.release()
out.release()
print(f"✅ Processing completed!")
print(f"✅ Saved output video: {output_path}")
print(f"✅ Total detections: {detection_count}")
