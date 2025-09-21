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

# -------------------- Args --------------------
def parse_args():
    parser = argparse.ArgumentParser(description='Test SSD model prediction on a video')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the trained model (.pth file)')
    parser.add_argument('--video_path', type=str, required=True,
                        help='Path to the input video')
    parser.add_argument('--net_type', type=str, default='mb1-ssd-lite',
                        choices=['vgg16-ssd', 'mb1-ssd', 'mb1-ssd-lite', 'mb2-ssd-lite', 'sq-ssd-lite'],
                        help='Network type (default: mb1-ssd-lite)')
    parser.add_argument('--labels', type=str, default=None,
                        help='Path to labels file. If not provided, will use default VOC classes')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='Directory to save output video (default: current directory)')
    parser.add_argument('--threshold', type=float, default=0.4,
                        help='Probability threshold for detections (default: 0.4)')
    parser.add_argument('--top_k', type=int, default=10,
                        help='Maximum number of detections to request from predictor (default: 10)')
    parser.add_argument('--candidate_size', type=int, default=200,
                        help='NMS candidate size inside predictor (default: 200)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda or cpu). If not specified, will auto-detect')
    parser.add_argument('--fps', type=float, default=None,
                        help='Output video FPS. If not specified, uses input video FPS')
    parser.add_argument('--skip_frames', type=int, default=1,
                        help='Process every N frames (default: 1, process all frames)')
    parser.add_argument('--max_frames', type=int, default=None,
                        help='Maximum number of frames to process (default: process entire video)')
    return parser.parse_args()

# -------------------- Utils --------------------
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

    net.load(model_path)
    predictor = predictor_func(net, candidate_size=candidate_size, device=device)
    return net, predictor

# -------------------- Top-1 selection --------------------
def select_top1(boxes, labels, probs):
    """Keep only the single highest-prob detection (or none if empty)."""
    if boxes is None or len(boxes) == 0:
        return boxes, labels, probs
    top = torch.argmax(probs)
    return boxes[top:top+1], labels[top:top+1], probs[top:top+1]

# -------------------- Viz --------------------
def visualize_predictions(image, boxes, labels, probs, class_names, threshold):
    """Draw bounding boxes and labels on image"""
    result_image = image.copy()
    if boxes is None or len(boxes) == 0:
        return result_image

    for i in range(boxes.size(0)):
        if probs[i] < threshold:
            continue
        box = boxes[i, :].int()
        label_idx = labels[i].item()
        prob = probs[i].item()

        cv2.rectangle(
            result_image,
            (box[0].item(), box[1].item()),
            (box[2].item(), box[3].item()),
            (0, 255, 0), 2
        )

        class_name = class_names[label_idx] if label_idx < len(class_names) else f"Class_{label_idx}"
        label_text = f"{class_name}: {prob:.2f}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

        cv2.rectangle(
            result_image,
            (box[0].item(), box[1].item() - th - 10),
            (box[0].item() + tw, box[1].item()),
            (0, 255, 0), -1
        )
        cv2.putText(
            result_image, label_text,
            (box[0].item(), box[1].item() - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )
    return result_image

# -------------------- Main loop --------------------
def process_video(video_path, predictor, class_names, args):
    """Process video and return output video path"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_fps = args.fps if args.fps else fps
    print(f"Video properties: {width}x{height}, {fps:.2f} FPS, {total_frames} frames")
    print(f"Output FPS: {output_fps:.2f}")

    input_path = Path(video_path)
    output_filename = f"{input_path.stem}_predictions{input_path.suffix}"
    output_path = os.path.join(args.output_dir, output_filename)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))
    if not out.isOpened():
        raise ValueError(f"Could not open output video writer: {output_path}")

    print(f"Processing video: {video_path}")
    print(f"Output will be saved to: {output_path}")

    frame_count = 0
    processed_count = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % args.skip_frames != 0:
                continue
            if args.max_frames and processed_count >= args.max_frames:
                break

            processed_count += 1

            # BGR -> RGB for model
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Model prediction (per-class NMS happens inside predictor)
            boxes, labels, probs = predictor.predict(frame_rgb, args.top_k, args.threshold)

            # Keep only the single highest-confidence detection
            boxes, labels, probs = select_top1(boxes, labels, probs)

            # Draw
            result_frame = visualize_predictions(frame, boxes, labels, probs, class_names, args.threshold) \
                           if boxes is not None and len(boxes) > 0 else frame

            out.write(result_frame)

            if processed_count % 30 == 0:
                elapsed = time.time() - start_time
                fps_processed = processed_count / elapsed if elapsed > 0 else 0
                total_to_process = total_frames // max(1, args.skip_frames)
                eta = (total_to_process - processed_count) / fps_processed if fps_processed > 0 else 0
                print(f"Processed {processed_count}/{total_to_process} frames "
                      f"({fps_processed:.1f} FPS, ETA: {eta:.1f}s)")
    finally:
        cap.release()
        out.release()

    elapsed = time.time() - start_time
    print(f"Processing completed! Processed {processed_count} frames in {elapsed:.1f}s "
          f"({processed_count / elapsed:.1f} FPS)")
    return output_path

def main():
    args = parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model file {args.model} not found!")
        sys.exit(1)
    if not os.path.exists(args.video_path):
        print(f"Error: Video file {args.video_path} not found!")
        sys.exit(1)

    # Device
    device = torch.device(args.device) if args.device else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Labels
    class_names = load_class_names(args.labels)
    num_classes = len(class_names)

    print(f"Model: {args.model}")
    print(f"Network type: {args.net_type}")
    print(f"Number of classes: {num_classes}")
    print(f"Video: {args.video_path}")
    print(f"Skip frames: {args.skip_frames}")
    if args.max_frames:
        print(f"Max frames: {args.max_frames}")

    try:
        print("Loading model...")
        _, predictor = create_model_and_predictor(
            args.net_type, num_classes, args.model, args.candidate_size, device
        )
        print("Model loaded successfully!")

        print("Processing video...")
        output_path = process_video(args.video_path, predictor, class_names, args)
        print(f"Video processing completed! Output saved to: {output_path}")

    except Exception as e:
        print(f"Error during video processing: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
