from datetime import datetime
import csv
import os

def mark_attendance(name, proof_image_path=None):
    # Create attendance_proofs directory if it doesn't exist
    proofs_dir = os.path.join(os.path.dirname(__file__), "..", "attendance_proofs")
    os.makedirs(proofs_dir, exist_ok=True)

    with open("attendance.csv","a",newline="") as f:
        writer = csv.writer(f)
        if proof_image_path:
            writer.writerow([name, datetime.now(), proof_image_path])
        else:
            writer.writerow([name, datetime.now()])