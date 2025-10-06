import os
import shutil
import random
from pathlib import Path
from collections import defaultdict
import json

def create_class_mapping():
    """Create consistent class mapping for both datasets"""
    # Define main waste categories
    class_mapping = {
        # Kaggle dataset mapping
        'cardboard': 'cardboard',
        'paper': 'paper', 
        'plastic': 'plastic',
        'metal': 'metal',
        'biological': 'organic',
        'battery': 'hazardous',
        'clothes': 'textile',
        'shoes': 'textile',
        'brown-glass': 'glass',
        'green-glass': 'glass', 
        'white-glass': 'glass',
        'trash': 'general_waste',
        
        # TrashNet dataset mapping
        'glass': 'glass'
    }
    
    return class_mapping

def count_images_in_folder(folder_path):
    """Count images in a folder"""
    if not os.path.exists(folder_path):
        return 0
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    count = 0
    for file in os.listdir(folder_path):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            count += 1
    return count

def analyze_datasets():
    """Analyze both datasets and show statistics"""
    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    kaggle_path = project_root / "dataset/raw/kaggle/garbage_classification"
    trashnet_path = project_root / "dataset/raw/trashnet/dataset-resized"
    
    class_mapping = create_class_mapping()
    
    print("🔍 Analyzing Datasets...")
    print("=" * 50)
    
    # Analyze Kaggle dataset
    print("📊 KAGGLE DATASET:")
    kaggle_stats = {}
    total_kaggle = 0
    
    for class_name in os.listdir(kaggle_path):
        class_folder = kaggle_path / class_name
        if class_folder.is_dir():
            count = count_images_in_folder(class_folder)
            mapped_class = class_mapping.get(class_name, class_name)
            kaggle_stats[class_name] = {'count': count, 'mapped_to': mapped_class}
            total_kaggle += count
            print(f"  {class_name:15} -> {mapped_class:15} : {count:4} images")
    
    print(f"  {'TOTAL':15} : {total_kaggle:4} images")
    
    # Analyze TrashNet dataset  
    print("\n📊 TRASHNET DATASET:")
    trashnet_stats = {}
    total_trashnet = 0
    
    for class_name in os.listdir(trashnet_path):
        class_folder = trashnet_path / class_name
        if class_folder.is_dir():
            count = count_images_in_folder(class_folder)
            mapped_class = class_mapping.get(class_name, class_name)
            trashnet_stats[class_name] = {'count': count, 'mapped_to': mapped_class}
            total_trashnet += count
            print(f"  {class_name:15} -> {mapped_class:15} : {count:4} images")
    
    print(f"  {'TOTAL':15} : {total_trashnet:4} images")
    
    # Combined statistics
    print("\n📈 COMBINED STATISTICS:")
    combined_stats = defaultdict(int)
    
    for class_info in kaggle_stats.values():
        combined_stats[class_info['mapped_to']] += class_info['count']
    
    for class_info in trashnet_stats.values():
        combined_stats[class_info['mapped_to']] += class_info['count']
    
    total_combined = sum(combined_stats.values())
    
    for mapped_class, count in sorted(combined_stats.items()):
        percentage = (count / total_combined) * 100
        print(f"  {mapped_class:15} : {count:4} images ({percentage:5.1f}%)")
    
    print(f"  {'TOTAL':15} : {total_combined:4} images")
    
    return kaggle_stats, trashnet_stats, combined_stats

def merge_and_split_datasets(train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    """Merge datasets and split into train/val/test"""
    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    kaggle_path = project_root / "dataset/raw/kaggle/garbage_classification"
    trashnet_path = project_root / "dataset/raw/trashnet/dataset-resized"
    
    # Output paths
    merged_path = project_root / "data/processed"
    split_path = project_root / "data/split"
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        (split_path / split).mkdir(parents=True, exist_ok=True)
    
    class_mapping = create_class_mapping()
    
    # Collect all images by final class
    images_by_class = defaultdict(list)
    
    print("\n🔄 Merging datasets...")
    
    # Process Kaggle dataset
    for class_name in os.listdir(kaggle_path):
        class_folder = kaggle_path / class_name
        if class_folder.is_dir():
            mapped_class = class_mapping.get(class_name, class_name)
            
            for img_file in class_folder.glob("*.jpg"):
                images_by_class[mapped_class].append({
                    'source_path': img_file,
                    'original_class': class_name,
                    'dataset': 'kaggle'
                })
    
    # Process TrashNet dataset
    for class_name in os.listdir(trashnet_path):
        class_folder = trashnet_path / class_name
        if class_folder.is_dir():
            mapped_class = class_mapping.get(class_name, class_name)
            
            for img_file in class_folder.glob("*.jpg"):
                images_by_class[mapped_class].append({
                    'source_path': img_file,
                    'original_class': class_name,
                    'dataset': 'trashnet'
                })
    
    # Split and copy images
    split_info = {}
    
    for final_class, images in images_by_class.items():
        print(f"Processing {final_class}: {len(images)} images")
        
        # Create class directories
        for split in ['train', 'val', 'test']:
            (split_path / split / final_class).mkdir(parents=True, exist_ok=True)
        
        # Shuffle images
        random.shuffle(images)
        
        # Calculate split indices
        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        # Split images
        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]
        
        split_info[final_class] = {
            'total': n_total,
            'train': len(train_images),
            'val': len(val_images),
            'test': len(test_images)
        }
        
        # Copy images to respective folders
        for split_name, split_images in [('train', train_images), ('val', val_images), ('test', test_images)]:
            for i, img_info in enumerate(split_images):
                src_path = img_info['source_path']
                
                # Create unique filename
                dataset_prefix = img_info['dataset']
                original_class = img_info['original_class']
                filename = f"{dataset_prefix}_{original_class}_{i:04d}_{src_path.name}"
                
                dst_path = split_path / split_name / final_class / filename
                
                try:
                    shutil.copy2(src_path, dst_path)
                except Exception as e:
                    print(f"Error copying {src_path}: {e}")
    
    # Save split information
    with open(split_path / "split_info.json", 'w') as f:
        json.dump(split_info, f, indent=2)
    
    # Print split summary
    print("\n📊 SPLIT SUMMARY:")
    print("=" * 50)
    for class_name, info in split_info.items():
        print(f"{class_name:15} | Train: {info['train']:4} | Val: {info['val']:4} | Test: {info['test']:4} | Total: {info['total']:4}")
    
    total_train = sum(info['train'] for info in split_info.values())
    total_val = sum(info['val'] for info in split_info.values())
    total_test = sum(info['test'] for info in split_info.values())
    total_all = sum(info['total'] for info in split_info.values())
    
    print("-" * 50)
    print(f"{'TOTAL':15} | Train: {total_train:4} | Val: {total_val:4} | Test: {total_test:4} | Total: {total_all:4}")
    
    print(f"\n✅ Dataset merged and split successfully!")
    print(f"📁 Output directory: {split_path}")
    
    return split_info

if __name__ == "__main__":
    print("🚀 Starting Dataset Processing...")
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Analyze datasets first
    kaggle_stats, trashnet_stats, combined_stats = analyze_datasets()
    
    # Ask user confirmation
    print(f"\n❓ Do you want to proceed with merging and splitting? (y/n): ", end="")
    response = input().lower().strip()
    
    if response in ['y', 'yes']:
        split_info = merge_and_split_datasets()
        print("\n🎉 Dataset processing completed!")
    else:
        print("❌ Operation cancelled.")
