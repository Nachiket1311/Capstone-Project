"""
Detailed analysis and testing helper for registered images in dataset1
Shows registration status and helps generate test samples from registered users.
Run this script from the root directory: python test_registered_images_details.py
"""

import json
import os
from pathlib import Path
from collections import defaultdict

def get_model_info():
    """Get complete database info for all models"""
    info = {}
    models = ['mtcnn - waveatom', 'yunet', 'yunet+waveatom']
    
    for model in models:
        db_path = os.path.join(os.getcwd(), model, 'database', 'users.json')
        if os.path.exists(db_path):
            with open(db_path, 'r') as f:
                data = json.load(f)
                info[model] = {
                    'total_users': len(data),
                    'users': set(data.keys()),
                    'db_path': db_path
                }
    return info

def get_dataset1_images():
    """Get all images from dataset1 with their person folders"""
    dataset1_path = os.path.join(os.getcwd(), 'dataset1')
    person_images = {}
    
    if os.path.exists(dataset1_path):
        for person in os.listdir(dataset1_path):
            person_path = os.path.join(dataset1_path, person)
            if os.path.isdir(person_path):
                images = [f for f in os.listdir(person_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                if images:
                    person_images[person] = {
                        'count': len(images),
                        'files': images,
                        'path': person_path
                    }
    
    return person_images

def analyze_registration_status(model_info, person_images):
    """Analyze which persons are registered in which models"""
    status_by_person = {}
    
    for person in person_images.keys():
        status_by_person[person] = {}
        image_count = person_images[person]['count']
        
        for model, info in model_info.items():
            is_registered = person in info['users']
            status_by_person[person][model] = is_registered
        
        # Overall status
        registered_in_models = sum(1 for v in status_by_person[person].values() if v)
        status_by_person[person]['registered_in'] = registered_in_models
        status_by_person[person]['images'] = image_count
    
    return status_by_person

def print_summary_by_registration(status_by_person):
    """Print summary grouped by registration count"""
    by_count = defaultdict(list)
    
    for person, status in status_by_person.items():
        registered_in = status['registered_in']
        by_count[registered_in].append((person, status['images']))
    
    print("\n5. REGISTRATION SUMMARY BY COUNT...")
    print("-" * 70)
    
    total_models = 3
    for count in range(total_models, -1, -1):
        persons = by_count[count]
        if count == total_models:
            label = f"✓ Registered in ALL {total_models} models"
        elif count > 0:
            label = f"⚠ Registered in {count}/{total_models} models"
        else:
            label = "✗ NOT registered in any model"
        
        print(f"\n{label}: {len(persons)} persons")
        total_images = sum(img_count for _, img_count in persons)
        print(f"  Total images available: {total_images}")
        
        if len(persons) <= 5:
            for person, img_count in sorted(persons):
                print(f"  - {person:<40} ({img_count} images)")

def print_model_overlap(model_info):
    """Print overlapping registrations between models"""
    print("\n6. MODEL COMPARISON...")
    print("-" * 70)
    
    models = list(model_info.keys())
    
    # All three models
    all_three = model_info[models[0]]['users'] & model_info[models[1]]['users'] & model_info[models[2]]['users']
    print(f"\nRegistered in all 3 models: {len(all_three)}")
    
    # Pairwise overlaps
    for i in range(len(models)):
        for j in range(i+1, len(models)):
            overlap = model_info[models[i]]['users'] & model_info[models[j]]['users']
            only_i = model_info[models[i]]['users'] - model_info[models[j]]['users']
            only_j = model_info[models[j]]['users'] - model_info[models[i]]['users']
            
            print(f"\n{models[i]} ↔ {models[j]}:")
            print(f"  Overlapping: {len(overlap)}")
            print(f"  Only in {models[i].split()[0]}: {len(only_i)}")
            print(f"  Only in {models[j].split()[0]}: {len(only_j)}")

def generate_test_samples(person_images, count=5):
    """Generate test samples from registered images"""
    print("\n7. SAMPLE TEST IMAGES (showing first 5 persons)...")
    print("-" * 70)
    
    for i, (person, info) in enumerate(sorted(person_images.items())[:count]):
        print(f"\n{i+1}. {person}")
        print(f"   Path: dataset1/{person}/")
        print(f"   Images: {info['count']}")
        for j, img in enumerate(info['files'][:3]):
            print(f"     - {img}")
        if len(info['files']) > 3:
            print(f"     ... and {len(info['files']) - 3} more images")

def main():
    print("=" * 70)
    print("REGISTERED IMAGES ANALYSIS - Detailed Registration Report".center(70))
    print("=" * 70)
    
    print("\n1. LOADING MODEL DATABASES...")
    print("-" * 70)
    model_info = get_model_info()
    for model, info in model_info.items():
        print(f"✓ {model:<20} - {info['total_users']} users registered")
    
    print("\n2. SCANNING DATASET1 IMAGES...")
    print("-" * 70)
    person_images = get_dataset1_images()
    total_images = sum(info['count'] for info in person_images.values())
    print(f"✓ Found {len(person_images)} persons")
    print(f"✓ Total images: {total_images}")
    
    print("\n3. ANALYZING REGISTRATION STATUS...")
    print("-" * 70)
    status_by_person = analyze_registration_status(model_info, person_images)
    
    fully_registered = sum(1 for s in status_by_person.values() if s['registered_in'] == 3)
    partially_registered = sum(1 for s in status_by_person.values() 
                               if 0 < s['registered_in'] < 3)
    not_registered = sum(1 for s in status_by_person.values() if s['registered_in'] == 0)
    
    print(f"✓ Fully registered (all 3 models): {fully_registered}")
    print(f"⚠ Partially registered: {partially_registered}")
    print(f"✗ Not registered: {not_registered}")
    
    print("\n4. IMAGE COUNT ANALYSIS...")
    print("-" * 70)
    image_counts = [info['count'] for info in person_images.values()]
    print(f"  Min images per person: {min(image_counts)}")
    print(f"  Max images per person: {max(image_counts)}")
    print(f"  Avg images per person: {sum(image_counts)/len(image_counts):.1f}")
    
    # Distribution
    distributions = defaultdict(int)
    for count in image_counts:
        if count < 5:
            distributions['<5'] += 1
        elif count < 10:
            distributions['5-9'] += 1
        elif count < 20:
            distributions['10-19'] += 1
        else:
            distributions['20+'] += 1
    
    print(f"\n  Distribution by image count:")
    for range_str in ['<5', '5-9', '10-19', '20+']:
        print(f"    {range_str:>6} images: {distributions[range_str]:3d} persons")
    
    print_summary_by_registration(status_by_person)
    print_model_overlap(model_info)
    generate_test_samples(person_images, count=5)
    
    print("\n" + "=" * 70)
    print("HOW TO USE THIS DATA FOR TESTING:".center(70))
    print("=" * 70)
    print("""
Since all dataset1 images are REGISTERED, you can test recognition by:

1. SAME-PERSON TEST (verify matching):
   - Take images from different 'dataset1/PersonName/' folders
   - Check if embeddings match within acceptable threshold
   
2. CROSS-MODEL CONSISTENCY TEST:
   - Compare embeddings generated by different models
   - Check consistency in person identification
   
3. MODEL ACCURACY TEST:
   - Run test_recognition.py with dataset1 images
   - Verify encoding and recognition accuracy
   
EXAMPLE: To test images for person 'Aditya':
   - Images: dataset1/Aditya/*.jpg
   - Expected: All should map to registered 'Aditya' in all models
""")
    
    print("=" * 70)
    print("Report generated successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()
