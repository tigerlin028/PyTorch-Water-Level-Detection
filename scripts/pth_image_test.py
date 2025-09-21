#!/usr/bin/env python3

import argparse
import cv2
import torch
import sys
import os
import time
from pathlib import Path

# Add parent directory to path so we can import vision module
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

# Import SSD model creators and predictors
from vision.ssd.vgg_ssd import create_vgg_ssd, create_vgg_ssd_predictor
from vision.ssd.mobilenetv1_ssd import create_mobilenetv1_ssd, create_mobilenetv1_ssd_predictor
from vision.ssd.mobilenetv1_ssd_lite import create_mobilenetv1_ssd_lite, create_mobilenetv1_ssd_lite_predictor
from vision.ssd.squeezenet_ssd_lite import create_squeezenet_ssd_lite, create_squeezenet_ssd_lite_predictor
from vision.ssd.mobilenet_v2_ssd_lite import create_mobilenetv2_ssd_lite, create_mobilenetv2_ssd_lite_predictor

# Default VOC class names (20 classes + background)
DEFAULT_CLASS_NAMES = [
    'BACKGROUND', 'aeroplane', 'bicycle', 'bird', 'boat',
    'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]

def parse_args():
    parser = argparse.ArgumentParser(description='Test SSD model prediction on an image')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the trained model (.pth file)')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Path to the input image')
    parser.add_argument('--net_type', type=str, default='mb1-ssd-lite',
                        choices=['vgg16-ssd', 'mb1-ssd', 'mb1-ssd-lite', 'mb2-ssd-lite', 'sq-ssd-lite'],
                        help='Network type (default: mb1-ssd-lite)')
    parser.add_argument('--labels', type=str, default=None,
                        help='Path to labels file. If not provided, will use default VOC classes')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='Directory to save output image (default: current directory)')
    parser.add_argument('--threshold', type=float, default=0.4,
                        help='Probability threshold for detections (default: 0.4)')
    parser.add_argument('--top_k', type=int, default=10,
                        help='Maximum number of detections to show (default: 10)')
    parser.add_argument('--candidate_size', type=int, default=200,
                        help='NMS candidate size (default: 200)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda or cpu). If not specified, will auto-detect')
    
    return parser.parse_args()

def load_class_names(labels_path):
    """Load class names from labels file or use default VOC classes"""
    if labels_path and os.path.exists(labels_path):
        with open(labels_path, 'r') as f:
            class_names = [name.strip() for name in f.readlines()]
        print(f"Loaded {len(class_names)} classes from {labels_path}")
        return class_names
    else:
        if labels_path:
            print(f"Warning: Labels file {labels_path} not found. Using default VOC classes.")
        else:
            print("Using default VOC classes.")
        return DEFAULT_CLASS_NAMES

def create_model_and_predictor(net_type, num_classes, model_path, candidate_size, device):
    """Create SSD model and predictor based on network type"""
    
    # Create model based on type
    if net_type == 'vgg16-ssd':
        net = create_vgg_ssd(num_classes, is_test=True)
        predictor_func = create_vgg_ssd_predictor
    elif net_type == 'mb1-ssd':
        net = create_mobilenetv1_ssd(num_classes, is_test=True)
        predictor_func = create_mobilenetv1_ssd_predictor
    elif net_type == 'mb1-ssd-lite':
        net = create_mobilenetv1_ssd_lite(num_classes, is_test=True)
        predictor_func = create_mobilenetv1_ssd_lite_predictor
    elif net_type == 'mb2-ssd-lite':
        net = create_mobilenetv2_ssd_lite(num_classes, is_test=True)
        predictor_func = create_mobilenetv2_ssd_lite_predictor
    elif net_type == 'sq-ssd-lite':
        net = create_squeezenet_ssd_lite(num_classes, is_test=True)
        predictor_func = create_squeezenet_ssd_lite_predictor
    else:
        raise ValueError(f"Unsupported net type: {net_type}")
    
    # Load model weights
    net.load(model_path)
    
    # Create predictor
    predictor = predictor_func(net, candidate_size=candidate_size, device=device)
    
    return net, predictor

def visualize_predictions(image, boxes, labels, probs, class_names, threshold):
    """Draw bounding boxes and labels on image"""
    result_image = image.copy()
    
    for i in range(boxes.size(0)):
        if probs[i] < threshold:
            continue
            
        box = boxes[i, :].int()
        label_idx = labels[i].item()
        prob = probs[i].item()
        
        # Draw bounding box
        cv2.rectangle(result_image, 
                      (box[0].item(), box[1].item()), 
                      (box[2].item(), box[3].item()), 
                      (0, 255, 0), 2)
        
        # Draw label and confidence
        if label_idx < len(class_names):
            class_name = class_names[label_idx]
        else:
            class_name = f"Class_{label_idx}"
            
        label_text = f"{class_name}: {prob:.2f}"
        
        # Calculate text size for background rectangle
        (text_width, text_height), _ = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        
        # Draw background rectangle for text
        cv2.rectangle(result_image,
                      (box[0].item(), box[1].item() - text_height - 10),
                      (box[0].item() + text_width, box[1].item()),
                      (0, 255, 0), -1)
        
        # Draw text
        cv2.putText(result_image, label_text,
                    (box[0].item(), box[1].item() - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    return result_image

def main():
    args = parse_args()
    
    # Validate input files
    if not os.path.exists(args.model):
        print(f"Error: Model file {args.model} not found!")
        sys.exit(1)
        
    if not os.path.exists(args.image_path):
        print(f"Error: Image file {args.image_path} not found!")
        sys.exit(1)
    
    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")
    
    # Load class names
    class_names = load_class_names(args.labels)
    num_classes = len(class_names)
    
    print(f"Model: {args.model}")
    print(f"Network type: {args.net_type}")
    print(f"Number of classes: {num_classes}")
    print(f"Image: {args.image_path}")
    
    try:
        # Create model and predictor
        print("Loading model...")
        net, predictor = create_model_and_predictor(
            args.net_type, num_classes, args.model, 
            args.candidate_size, device)
        print("Model loaded successfully!")
        
        # Load and process image
        print("Processing image...")
        orig_image = cv2.imread(args.image_path)
        if orig_image is None:
            print(f"Error: Could not load image {args.image_path}")
            sys.exit(1)
            
        # Convert BGR to RGB for the model
        image_rgb = cv2.cvtColor(orig_image, cv2.COLOR_BGR2RGB)
        
        # Run prediction
        print("Running inference...")
        boxes, labels, probs = predictor.predict(image_rgb, args.top_k, args.threshold)
        
        print(f"Found {len(probs)} detections above threshold {args.threshold}")
        
        # Print detection results
        for i in range(len(probs)):
            label_idx = labels[i].item()
            prob = probs[i].item()
            box = boxes[i, :]
            
            if label_idx < len(class_names):
                class_name = class_names[label_idx]
            else:
                class_name = f"Class_{label_idx}"
                
            print(f"  {class_name}: {prob:.3f} at [{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}]")
        
        # Visualize results
        if len(probs) > 0:
            result_image = visualize_predictions(
                orig_image, boxes, labels, probs, class_names, args.threshold)
        else:
            result_image = orig_image
            print("No detections found.")
        
        # Save output image
        input_path = Path(args.image_path)
        output_filename = f"{input_path.stem}_predictions{input_path.suffix}"
        output_path = os.path.join(args.output_dir, output_filename)
        
        cv2.imwrite(output_path, result_image)
        print(f"Output saved to: {output_path}")
        
    except Exception as e:
        print(f"Error during inference: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main() 