#!/usr/bin/env python3
"""
Script to analyze class distribution in VOC dataset to check for imbalance issues.
"""

import os
import xml.etree.ElementTree as ET
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

def analyze_voc_balance(voc_root):
    """
    Analyze the class distribution in VOC dataset.
    
    Args:
        voc_root (str): Path to VOC dataset root directory
    """
    annotations_dir = os.path.join(voc_root, 'Annotations')
    label_file = os.path.join(voc_root, 'labelmap.txt')
    
    # Read class names
    with open(label_file, 'r') as f:
        class_names = [line.strip() for line in f.readlines()]
    
    print(f"Classes: {class_names}")
    
    # Count instances per class
    class_counts = defaultdict(int)
    image_class_counts = defaultdict(set)  # image_id -> set of classes in that image
    
    # Process all annotation files
    annotation_files = [f for f in os.listdir(annotations_dir) if f.endswith('.xml')]
    print(f"Found {len(annotation_files)} annotation files")
    
    for xml_file in annotation_files:
        xml_path = os.path.join(annotations_dir, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        image_id = xml_file.replace('.xml', '')
        classes_in_image = set()
        
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name in class_names:
                class_counts[class_name] += 1
                classes_in_image.add(class_name)
        
        # Record which classes appear in this image
        for class_name in classes_in_image:
            image_class_counts[class_name].add(image_id)
    
    # Print statistics
    print("\n=== Class Distribution Analysis ===")
    print(f"{'Class':<15} {'Instances':<12} {'Images':<10} {'Avg per Image':<15}")
    print("-" * 55)
    
    total_instances = sum(class_counts.values())
    total_images = len(annotation_files)
    
    for class_name in class_names:
        instances = class_counts[class_name]
        images = len(image_class_counts[class_name])
        avg_per_image = instances / images if images > 0 else 0
        
        print(f"{class_name:<15} {instances:<12} {images:<10} {avg_per_image:<15.2f}")
    
    print("-" * 55)
    print(f"{'TOTAL':<15} {total_instances:<12} {total_images:<10}")
    
    # Calculate imbalance metrics
    print("\n=== Imbalance Analysis ===")
    if len(class_names) > 1:
        instances_list = [class_counts[cls] for cls in class_names if cls != 'background']
        min_instances = min(instances_list)
        max_instances = max(instances_list)
        imbalance_ratio = max_instances / min_instances if min_instances > 0 else float('inf')
        
        print(f"Minimum instances per class: {min_instances}")
        print(f"Maximum instances per class: {max_instances}")
        print(f"Imbalance ratio (max/min): {imbalance_ratio:.2f}")
        
        if imbalance_ratio > 10:
            print("⚠️  HIGH IMBALANCE DETECTED! Consider using --balance-data flag.")
        elif imbalance_ratio > 5:
            print("⚠️  MODERATE IMBALANCE DETECTED! Consider using --balance-data flag.")
        else:
            print("✅ Dataset appears reasonably balanced.")
    
    # Create visualization
    if len(class_names) > 1:
        plt.figure(figsize=(12, 6))
        
        # Instance count plot
        plt.subplot(1, 2, 1)
        classes = [cls for cls in class_names if cls != 'background']
        counts = [class_counts[cls] for cls in classes]
        plt.bar(classes, counts)
        plt.title('Instances per Class')
        plt.ylabel('Number of Instances')
        plt.xticks(rotation=45)
        
        # Images per class plot
        plt.subplot(1, 2, 2)
        image_counts = [len(image_class_counts[cls]) for cls in classes]
        plt.bar(classes, image_counts)
        plt.title('Images per Class')
        plt.ylabel('Number of Images')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('voc_class_distribution.png', dpi=300, bbox_inches='tight')
        print(f"\n📊 Visualization saved as 'voc_class_distribution.png'")
    
    return class_counts, image_class_counts

if __name__ == "__main__":
    voc_root = "data/VOC"
    analyze_voc_balance(voc_root) 