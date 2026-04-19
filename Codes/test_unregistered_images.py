"""
Script to identify images from dataset1 that are NOT used in registration
across all models (mtcnn, yunet, yunet+waveatom).
Run this script from the root directory: python test_unregistered_images.py
"""

import json
import os
from pathlib import Path
from collections import defaultdict

def get_registered_users(models_dir):
    """
    Get registered users from all models
    Returns: dict with model names as keys and set of registered users as values
    """
    registered = {}
    models = ['mtcnn - waveatom', 'yunet', 'yunet+waveatom']
    
    for model in models:
        db_path = os.path.join(models_dir, model, 'database', 'users.json')
        if os.path.exists(db_path):
            with open(db_path, 'r') as f:
                data = json.load(f)
                registered[model] = set(data.keys())
                print(f"✓ {model}: {len(data)} registered users")
        else:
            print(f"✗ {model}: Database not found at {db_path}")
            registered[model] = set()
    
    return registered

def get_dataset1_persons(dataset_dir):
    """
    Get all person folder names from dataset1
    Returns: set of person names
    """
    dataset1_path = os.path.join(dataset_dir, 'dataset1')
    persons = set()
    
    if os.path.exists(dataset1_path):
        for item in os.listdir(dataset1_path):
            item_path = os.path.join(dataset1_path, item)
            if os.path.isdir(item_path):
                persons.add(item)
        print(f"✓ Dataset1: Found {len(persons)} person folders")
    else:
        print(f"✗ Dataset1 not found at {dataset1_path}")
    
    return persons

def find_unregistered(dataset1_persons, registered_all):
    """
    Find persons in dataset1 that are not registered in any model
    """
    # Get union of all registered persons across all models
    all_registered = set()
    for model_users in registered_all.values():
        all_registered.update(model_users)
    
    # Find unregistered
    unregistered = dataset1_persons - all_registered
    return unregistered, all_registered

def generate_detailed_report(dataset_dir, registered_all, dataset1_persons):
    """
    Generate detailed report showing registration status per model
    """
    models = list(registered_all.keys())
    
    # Initialize tracking
    registration_status = defaultdict(lambda: {model: False for model in models})
    
    # Mark registered persons
    for model, users in registered_all.items():
        for user in users:
            registration_status[user][model] = True
    
    # Count by status
    fully_registered = 0  # Registered in all models
    partially_registered = 0  # Registered in some but not all models
    unregistered = 0  # Not registered in any model
    
    for person in dataset1_persons:
        status = registration_status[person]
        registered_count = sum(1 for v in status.values() if v)
        
        if registered_count == 0:
            unregistered += 1
        elif registered_count == len(models):
            fully_registered += 1
        else:
            partially_registered += 1
    
    return {
        'fully_registered': fully_registered,
        'partially_registered': partially_registered,
        'unregistered': unregistered
    }

def main():
    print("=" * 70)
    print("UNREGISTERED IMAGES TEST - Dataset1 Analysis".center(70))
    print("=" * 70)
    
    root_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("\n1. SCANNING MODELS DATABASE...")
    print("-" * 70)
    registered_all = get_registered_users(root_dir)
    
    print("\n2. SCANNING DATASET1...")
    print("-" * 70)
    dataset1_persons = get_dataset1_persons(root_dir)
    
    print("\n3. FINDING UNREGISTERED ENTRIES...")
    print("-" * 70)
    unregistered, all_registered = find_unregistered(dataset1_persons, registered_all)
    
    print(f"Total persons in dataset1: {len(dataset1_persons)}")
    print(f"Total registered persons (all models): {len(all_registered)}")
    print(f"Total UNREGISTERED persons: {len(unregistered)}")
    
    # Detailed breakdown
    print("\n4. DETAILED REGISTRATION STATUS...")
    print("-" * 70)
    status = generate_detailed_report(root_dir, registered_all, dataset1_persons)
    print(f"✓ Fully registered (in all models): {status['fully_registered']}")
    print(f"⚠ Partially registered (in some models): {status['partially_registered']}")
    print(f"✗ Unregistered (in no model): {status['unregistered']}")
    
    # List unregistered persons
    if unregistered:
        print("\n5. UNREGISTERED PERSONS LIST...")
        print("-" * 70)
        unregistered_sorted = sorted(list(unregistered))
        for i, person in enumerate(unregistered_sorted, 1):
            person_path = os.path.join(root_dir, 'dataset1', person)
            # Count images in person folder
            image_count = 0
            if os.path.exists(person_path):
                image_count = len([f for f in os.listdir(person_path) 
                                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            
            print(f"{i:4d}. {person:<40} ({image_count} images)")
        
        # Summary statistics
        print("\n6. STATISTICS...")
        print("-" * 70)
        print(f"Total unregistered persons: {len(unregistered)}")
        print(f"Percentage unregistered: {len(unregistered)/len(dataset1_persons)*100:.2f}%")
    else:
        print("\n✓ All persons from dataset1 are registered in at least one model!")
    
    print("\n" + "=" * 70)
    print("Report generated successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()
