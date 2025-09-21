#!/usr/bin/env python3
"""
VOC Dataset Random Splitter

This script randomly splits a VOC dataset into training and test sets with an 80:20 ratio.
- 80% of the data remains in data/VOC
- 20% of the data is moved to data/test/VOC

The script handles:
- JPEG images and their corresponding XML annotations
- Directory structure preservation
- Random sampling for fair split
- Safety checks to prevent data loss
"""

import os
import random
import shutil
import argparse
from pathlib import Path
from typing import List, Tuple
from PIL import Image
import xml.etree.ElementTree as ET

def get_image_annotation_pairs(voc_dir: Path) -> List[Tuple[Path, Path]]:
    """
    Get all image-annotation pairs from the VOC dataset.
    
    Args:
        voc_dir: Path to the VOC directory
        
    Returns:
        List of tuples containing (image_path, annotation_path)
    """
    images_dir = voc_dir / "JPEGImages"
    annotations_dir = voc_dir / "Annotations"
    
    pairs = []
    
    # Get all image files (JPG only, PNG files should be converted first)
    for img_file in images_dir.glob("*.jpg"):
        # Find corresponding annotation file
        annotation_file = annotations_dir / f"{img_file.stem}.xml"
        
        if annotation_file.exists():
            pairs.append((img_file, annotation_file))
        else:
            print(f"Warning: No annotation found for {img_file.name}")
    
    return pairs

def create_directory_structure(target_dir: Path):
    """Create the VOC directory structure."""
    subdirs = ["JPEGImages", "Annotations", "ImageSets/Main", "ImageSets/Action", 
               "ImageSets/Layout", "ImageSets/Segmentation"]
    
    for subdir in subdirs:
        (target_dir / subdir).mkdir(parents=True, exist_ok=True)

def move_files(pairs: List[Tuple[Path, Path]], target_voc_dir: Path):
    """Move image-annotation pairs to target directory."""
    target_images_dir = target_voc_dir / "JPEGImages"
    target_annotations_dir = target_voc_dir / "Annotations"
    
    for img_path, ann_path in pairs:
        # Move image
        target_img_path = target_images_dir / img_path.name
        shutil.move(str(img_path), str(target_img_path))
        
        # Move annotation
        target_ann_path = target_annotations_dir / ann_path.name
        shutil.move(str(ann_path), str(target_ann_path))

def copy_labels_file(source_voc_dir: Path, target_voc_dir: Path):
    """Copy the labelmap.txt file to the target directory."""
    source_labels = source_voc_dir / "labelmap.txt"
    target_labels = target_voc_dir / "labelmap.txt"
    
    if source_labels.exists():
        shutil.copy2(str(source_labels), str(target_labels))
        print(f"Copied labelmap.txt to {target_labels}")

def update_imagesets(voc_dir: Path, moved_files: List[str], split_name: str):
    """Update ImageSets files after the split."""
    imagesets_dir = voc_dir / "ImageSets" / "Main"
    
    # Create new split file
    split_file = imagesets_dir / f"{split_name}.txt"
    with open(split_file, 'w') as f:
        for filename in sorted(moved_files):
            # Remove extension for ImageSets format
            f.write(f"{Path(filename).stem}\n")
    
    print(f"Created {split_file} with {len(moved_files)} entries")

def convert_png_to_jpg(voc_dir: Path):
    """
    Convert PNG images to JPG format and update corresponding XML annotations.
    
    Args:
        voc_dir: Path to the VOC directory
    """
    images_dir = voc_dir / "JPEGImages"
    annotations_dir = voc_dir / "Annotations"
    
    png_files = list(images_dir.glob("*.png"))
    
    if not png_files:
        print("No PNG files found to convert")
        return
    
    print(f"Found {len(png_files)} PNG files to convert to JPG...")
    
    for png_file in png_files:
        try:
            # Convert PNG to JPG
            with Image.open(png_file) as img:
                # Convert RGBA to RGB if necessary
                if img.mode in ('RGBA', 'LA'):
                    # Create a white background
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    if img.mode == 'RGBA':
                        background.paste(img, mask=img.split()[-1])  # Use alpha channel as mask
                    else:
                        background.paste(img, mask=img.split()[-1])  # Use alpha channel as mask
                    img = background
                elif img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Save as JPG
                jpg_file = images_dir / f"{png_file.stem}.jpg"
                img.save(jpg_file, 'JPEG', quality=95)
            
            # Update corresponding XML annotation file
            xml_file = annotations_dir / f"{png_file.stem}.xml"
            if xml_file.exists():
                try:
                    tree = ET.parse(xml_file)
                    root = tree.getroot()
                    
                    # Update filename in XML
                    filename_elem = root.find('filename')
                    if filename_elem is not None:
                        filename_elem.text = f"{png_file.stem}.jpg"
                    
                    # Update path if it exists
                    path_elem = root.find('path')
                    if path_elem is not None:
                        old_path = path_elem.text
                        if old_path:
                            path_elem.text = old_path.replace(png_file.name, f"{png_file.stem}.jpg")
                    
                    # Save updated XML
                    tree.write(xml_file, encoding='utf-8', xml_declaration=True)
                    
                except ET.ParseError as e:
                    print(f"Warning: Could not parse XML file {xml_file}: {e}")
            
            # Remove original PNG file
            png_file.unlink()
            print(f"Converted {png_file.name} -> {jpg_file.name}")
            
        except Exception as e:
            print(f"Error converting {png_file.name}: {e}")
    
    print(f"PNG to JPG conversion completed")

def split_voc_dataset(source_dir: str = "data/VOC", 
                     test_dir: str = "data/test/VOC", 
                     train_ratio: float = 0.8,
                     random_seed: int = 42,
                     convert_png: bool = True):
    """
    Split VOC dataset randomly into train and test sets.
    
    Args:
        source_dir: Source VOC directory path
        test_dir: Target test VOC directory path
        train_ratio: Ratio of data to keep in training set (0.0-1.0)
        random_seed: Random seed for reproducible splits
        convert_png: Whether to convert PNG images to JPG first
    """
    
    # Convert to Path objects
    source_path = Path(source_dir)
    test_path = Path(test_dir)
    
    # Validation
    if not source_path.exists():
        raise FileNotFoundError(f"Source directory {source_path} does not exist")
    
    if not (source_path / "JPEGImages").exists():
        raise FileNotFoundError(f"JPEGImages directory not found in {source_path}")
        
    if not (source_path / "Annotations").exists():
        raise FileNotFoundError(f"Annotations directory not found in {source_path}")
    
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0.0 and 1.0")
    
    # Set random seed for reproducibility
    random.seed(random_seed)
    
    # Convert any PNG files to JPG first if requested
    if convert_png:
        print("Converting PNG files to JPG format...")
        convert_png_to_jpg(source_path)
    
    # Get all image-annotation pairs
    print("Scanning dataset...")
    pairs = get_image_annotation_pairs(source_path)
    total_samples = len(pairs)
    
    if total_samples == 0:
        raise ValueError("No valid image-annotation pairs found in the dataset")
    
    print(f"Found {total_samples} image-annotation pairs")
    
    # Calculate split sizes
    train_size = int(total_samples * train_ratio)
    test_size = total_samples - train_size
    
    print(f"Split: {train_size} training, {test_size} test samples")
    print(f"Ratio: {train_size/total_samples:.1%} train, {test_size/total_samples:.1%} test")
    
    # Randomly shuffle the pairs
    random.shuffle(pairs)
    
    # Split the data
    test_pairs = pairs[:test_size]
    
    # Create target directory structure
    print(f"Creating directory structure in {test_path}...")
    create_directory_structure(test_path)
    
    # Copy labelmap.txt to test directory
    copy_labels_file(source_path, test_path)
    
    # Move test files
    print(f"Moving {len(test_pairs)} files to test directory...")
    move_files(test_pairs, test_path)
    
    # Update ImageSets
    test_filenames = [pair[0].name for pair in test_pairs]
    update_imagesets(test_path, test_filenames, "test")
    
    # Update train ImageSets for remaining files
    remaining_pairs = pairs[test_size:]
    train_filenames = [pair[0].name for pair in remaining_pairs]
    update_imagesets(source_path, train_filenames, "trainval")
    
    print(f"\nDataset split completed successfully!")
    print(f"Training set: {len(remaining_pairs)} samples in {source_path}")
    print(f"Test set: {len(test_pairs)} samples in {test_path}")

def main():
    parser = argparse.ArgumentParser(description="Split VOC dataset randomly")
    parser.add_argument("--source", default="data/VOC", 
                       help="Source VOC directory (default: data/VOC)")
    parser.add_argument("--test-dir", default="data/test/VOC",
                       help="Target test directory (default: data/test/VOC)")
    parser.add_argument("--train-ratio", type=float, default=0.8,
                       help="Training set ratio (default: 0.8)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed (default: 42)")
    parser.add_argument("--dry-run", action="store_true",
                       help="Show what would be done without actually moving files")
    parser.add_argument("--convert-png", action="store_true", default=True,
                       help="Convert PNG images to JPG format first (default: True)")
    parser.add_argument("--no-convert-png", action="store_false", dest="convert_png",
                       help="Skip PNG to JPG conversion")
    
    args = parser.parse_args()
    
    if args.dry_run:
        print("DRY RUN MODE - No files will be moved")
        source_path = Path(args.source)
        pairs = get_image_annotation_pairs(source_path)
        total_samples = len(pairs)
        train_size = int(total_samples * args.train_ratio)
        test_size = total_samples - train_size
        
        print(f"Would split {total_samples} samples:")
        print(f"  Training: {train_size} samples ({train_size/total_samples:.1%})")
        print(f"  Test: {test_size} samples ({test_size/total_samples:.1%})")
        return
    
    # Confirm before proceeding
    print(f"This will move ~{(1-args.train_ratio)*100:.0f}% of data from {args.source} to {args.test_dir}")
    response = input("Continue? (y/N): ")
    
    if response.lower() != 'y':
        print("Operation cancelled")
        return
    
    try:
        split_voc_dataset(
            source_dir=args.source,
            test_dir=args.test_dir,
            train_ratio=args.train_ratio,
            random_seed=args.seed,
            convert_png=args.convert_png
        )
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())