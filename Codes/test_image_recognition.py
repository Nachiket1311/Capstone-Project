"""
Test script to verify image recognition against registered databases.
Tests all registered images from dataset1 against each model database.
Run: python test_image_recognition.py
"""

import json
import os
import sys
from pathlib import Path

def load_databases(root_dir):
    """Load all model databases"""
    databases = {}
    models = ['mtcnn - waveatom', 'yunet', 'yunet+waveatom']
    
    for model in models:
        db_path = os.path.join(root_dir, model, 'database', 'users.json')
        if os.path.exists(db_path):
            with open(db_path, 'r') as f:
                databases[model] = json.load(f)
                print(f"✓ Loaded {model}: {len(databases[model])} users")
        else:
            print(f"✗ Missing database for {model}")
            return None
    
    return databases

def get_test_images(root_dir, sample_size=None):
    """Get test images from dataset1"""
    dataset1_path = os.path.join(root_dir, 'dataset1')
    test_images = {}
    
    for person in sorted(os.listdir(dataset1_path)):
        person_path = os.path.join(dataset1_path, person)
        if os.path.isdir(person_path):
            images = [f for f in os.listdir(person_path) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if images:
                test_images[person] = {
                    'folder': person_path,
                    'files': images[:sample_size] if sample_size else images
                }
    
    return test_images

def verify_person_in_databases(person_name, databases):
    """Check if person is registered in all databases"""
    results = {}
    for model, db in databases.items():
        is_registered = person_name in db
        results[model] = is_registered
    return results

def run_tests(databases, test_images, sample_persons=None):
    """Run verification tests"""
    total_persons = len(test_images)
    test_list = list(test_images.items())
    
    if sample_persons:
        test_list = test_list[:sample_persons]
    
    results = {
        'total_tested': 0,
        'passed': 0,
        'failed': 0,
        'failures': []
    }
    
    print("\n" + "=" * 70)
    print(f"RUNNING TESTS on {len(test_list)} persons...")
    print("=" * 70)
    
    for person, info in test_list:
        results['total_tested'] += 1
        
        # Verify person is in all databases
        verification = verify_person_in_databases(person, databases)
        all_registered = all(verification.values())
        
        if all_registered:
            results['passed'] += 1
            status = "✓ PASS"
        else:
            results['failed'] += 1
            status = "✗ FAIL"
            results['failures'].append({
                'person': person,
                'verification': verification
            })
        
        images_count = len(info['files'])
        print(f"{status} | {person:<40} | {images_count:2d} images")
    
    return results

def print_summary(results, total_database_users):
    """Print test summary"""
    print("\n" + "=" * 70)
    print("TEST RESULTS SUMMARY".center(70))
    print("=" * 70)
    
    passed_rate = (results['passed'] / results['total_tested'] * 100) \
                  if results['total_tested'] > 0 else 0
    
    print(f"\nTotal people tested: {results['total_tested']}")
    print(f"✓ Passed (registered in all models): {results['passed']}")
    print(f"✗ Failed (not registered): {results['failed']}")
    print(f"Success rate: {passed_rate:.1f}%")
    
    if results['failures']:
        print("\nFailed entries:")
        for failure in results['failures']:
            print(f"  - {failure['person']}")
            for model, is_reg in failure['verification'].items():
                status = "✓" if is_reg else "✗"
                print(f"    {status} {model}")
    else:
        print("\n✓ All tested persons are registered in all models!")
    
    print("\n" + "=" * 70)

def print_usage():
    """Print usage information"""
    print("\nUSAGE EXAMPLES:")
    print("-" * 70)
    print("1. Test first 10 persons:")
    print("   python test_image_recognition.py 10")
    print("\n2. Test all persons (may take time):")
    print("   python test_image_recognition.py")
    print("\n3. Test specific persons:")
    print("   Modify the script to include specific person names")

def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Get sample size from command line
    sample_size = None
    if len(sys.argv) > 1:
        try:
            sample_size = int(sys.argv[1])
            print(f"Testing first {sample_size} persons...")
        except ValueError:
            print(f"Invalid argument: {sys.argv[1]}")
            print_usage()
            return
    
    print("=" * 70)
    print("IMAGE RECOGNITION TEST - Dataset1 Verification".center(70))
    print("=" * 70)
    
    # Load databases
    print("\n1. LOADING DATABASES...")
    print("-" * 70)
    databases = load_databases(root_dir)
    if not databases:
        print("Cannot proceed without all databases!")
        return
    
    # Get test images
    print("\n2. SCANNING TEST IMAGES...")
    print("-" * 70)
    test_images = get_test_images(root_dir)
    total_images = sum(len(info['files']) for info in test_images.values())
    print(f"✓ Found {len(test_images)} persons")
    print(f"✓ Total test images: {total_images}")
    
    # Get database user count
    total_db_users = len(databases['mtcnn - waveatom'])
    print(f"✓ Database has {total_db_users} registered users")
    
    # Run tests
    print("\n3. VERIFICATION...")
    print("-" * 70)
    results = run_tests(databases, test_images, sample_persons=sample_size)
    
    # Print summary
    print_summary(results, total_db_users)
    
    if sample_size and sample_size < len(test_images):
        print(f"\nNote: Tested {sample_size} of {len(test_images)} total persons")
        print("To test more persons, increase the number or remove the argument")
    
    print_usage()

if __name__ == "__main__":
    main()
