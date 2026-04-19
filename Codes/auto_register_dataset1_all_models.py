import os
import subprocess
import sys


def run_script(script_path):
    print(f"\n[RUN] {script_path}")
    result = subprocess.run([sys.executable, script_path], check=False)
    if result.returncode != 0:
        print(f"[FAIL] Exit code {result.returncode}: {script_path}")
        return False
    print(f"[OK] {script_path}")
    return True


def main():
    root = os.path.dirname(__file__)
    scripts = [
        os.path.join(root, "yunet", "auto_register_dataset1.py"),
        os.path.join(root, "mtcnn - waveatom", "auto_register_dataset1.py"),
        os.path.join(root, "yunet+waveatom", "auto_register_dataset1.py"),
    ]

    all_ok = True
    for script in scripts:
        if not os.path.isfile(script):
            print(f"[FAIL] Missing script: {script}")
            all_ok = False
            continue
        ok = run_script(script)
        all_ok = all_ok and ok

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
