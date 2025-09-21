#!/usr/bin/env python3
# converts a saved PyTorch model to ONNX format
import os
import sys
import argparse

# Add parent directory to path so we can import vision module
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import torch.onnx

from vision.ssd.vgg_ssd import create_vgg_ssd
from vision.ssd.mobilenetv1_ssd import create_mobilenetv1_ssd
from vision.ssd.mobilenetv1_ssd_lite import create_mobilenetv1_ssd_lite
from vision.ssd.squeezenet_ssd_lite import create_squeezenet_ssd_lite
from vision.ssd.mobilenet_v2_ssd_lite import create_mobilenetv2_ssd_lite

from vision.ssd.config import mobilenetv1_ssd_config


def detect_num_classes_from_checkpoint(checkpoint_path):
    """Detect the number of classes from a saved checkpoint"""
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Look for classification header bias to determine number of classes
        for key in checkpoint.keys():
            if 'classification_headers' in key and '.3.' in key and 'bias' in key:
                bias_shape = checkpoint[key].shape[0]
                num_classes = bias_shape // 6  # 6 default boxes per feature map
                print(f"=> detected {num_classes} classes from checkpoint ({key}: {checkpoint[key].shape})")
                return num_classes
        
        # Fallback: couldn't detect from checkpoint
        print("=> warning: couldn't detect number of classes from checkpoint")
        return None
        
    except Exception as e:
        print(f"=> warning: error reading checkpoint: {e}")
        return None


# parse command line
parser = argparse.ArgumentParser()
parser.add_argument('--net', default="ssd-mobilenet", help="The network architecture, it can be mb1-ssd (aka ssd-mobilenet), mb1-ssd-lite, mb2-ssd-lite or vgg16-ssd.")
parser.add_argument('--input', type=str, default='', help="path to input PyTorch model (.pth checkpoint)")
parser.add_argument('--output', type=str, default='', help="desired path of converted ONNX model (default: <NET>.onnx)")
parser.add_argument('--labels', type=str, default='labelmap.txt', help="name of the class labels file")
parser.add_argument('--resolution', type=int, default=300, help="the NxN pixel resolution of the model (can be changed for mb1-ssd only)")
parser.add_argument('--batch-size', type=int, default=1, help="batch size of the model to be exported (default=1)")
parser.add_argument('--model-dir', type=str, default='', help="directory to look for the input PyTorch model in, and export the converted ONNX model to (if --output doesn't specify a directory)")

args = parser.parse_args() 
print(args)

# set the device
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"=> running on device {device}")

# format input model paths
if args.model_dir:
    args.model_dir = os.path.expanduser(args.model_dir)
    
    # find the checkpoint with the lowest loss
    if not args.input:
        best_loss = 10000
        for index, file in enumerate(os.listdir(args.model_dir)):
            if not file.endswith(".pth"):
                continue
            try:
                loss = float(file[file.rfind("-")+1:len(file)-4])
                if loss < best_loss:
                    best_loss = loss
                    args.input = os.path.join(args.model_dir, file)
            except ValueError:
                args.input = os.path.join(args.model_dir, file)
                continue    

        if not args.input:
            raise IOError(f"couldn't find valid .pth checkpoint under '{args.model_dir}'")
            
        print(f"=> found best checkpoint with loss {best_loss} ({args.input})")
        
    # append the model dir (if needed)
    if not os.path.isfile(args.input):
	    args.input = os.path.join(args.model_dir, args.input)

    if not os.path.isfile(args.labels):
        args.labels = os.path.join(args.model_dir, args.labels)

# First, detect the number of classes from the checkpoint
checkpoint_num_classes = detect_num_classes_from_checkpoint(args.input)

# Read class names from labelmap for reference
class_names = [name.strip() for name in open(args.labels).readlines()]
labelmap_num_classes = len(class_names)

# Use checkpoint's class count if detected, otherwise fall back to labelmap
if checkpoint_num_classes is not None:
    num_classes = checkpoint_num_classes
    print(f"=> using {num_classes} classes from checkpoint (labelmap has {labelmap_num_classes})")
    
    # Extend or truncate class_names to match checkpoint
    if num_classes > labelmap_num_classes:
        # Add generic class names for missing classes
        for i in range(labelmap_num_classes, num_classes):
            class_names.append(f"class_{i}")
        print(f"=> extended class names: {class_names}")
    elif num_classes < labelmap_num_classes:
        # Truncate class names
        class_names = class_names[:num_classes]
        print(f"=> truncated class names: {class_names}")
else:
    num_classes = labelmap_num_classes
    print(f"=> using {num_classes} classes from labelmap")

# construct the network architecture
print(f"=> creating network:  {args.net}")
print(f"=> num classes:       {num_classes}")
print(f"=> resolution:        {args.resolution}x{args.resolution}")

if args.net == 'vgg16-ssd':
    net = create_vgg_ssd(num_classes, is_test=True)
elif args.net == 'mb1-ssd' or args.net == 'ssd-mobilenet':
    mobilenetv1_ssd_config.set_image_size(args.resolution)
    net = create_mobilenetv1_ssd(num_classes, is_test=True)
elif args.net == 'mb1-ssd-lite':
    net = create_mobilenetv1_ssd_lite(num_classes, is_test=True)
elif args.net == 'mb2-ssd-lite':
    net = create_mobilenetv2_ssd_lite(num_classes, is_test=True)
elif args.net == 'sq-ssd-lite':
    net = create_squeezenet_ssd_lite(num_classes, is_test=True)
else:
    print("The net type is wrong. It should be one of vgg16-ssd, mb1-ssd and mb1-ssd-lite.")
    sys.exit(1)
    
# load the model checkpoint
print(f"=> loading checkpoint:  {args.input}")

net.load(args.input)
net.to(device)
net.eval()

# create example image data
dummy_input = torch.randn(args.batch_size, 3, args.resolution, args.resolution).cuda()

# format output model path
if not args.output:
	args.output = args.net + '.onnx'

if args.model_dir and args.output.find('/') == -1 and args.output.find('\\') == -1:
	args.output = os.path.join(args.model_dir, args.output)

# export to ONNX
input_names = ['input_0']  # Changed from '' to 'input' for TensorRT compatibility
output_names = ['scores', 'boxes']

print("=> exporting model to ONNX...")
torch.onnx.export(net, dummy_input, args.output, verbose=True, input_names=input_names, output_names=output_names)
print(f"model exported to:  {args.output}")
