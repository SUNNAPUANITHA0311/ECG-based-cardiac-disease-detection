"""
ZIP Packaging and Verification Script for ECG Cardiac Disease Project
Packages the complete, clean, runnable project into ECG_Cardiac_Disease_Project_Final.zip
and tests integrity via test extraction.
"""

import os
import zipfile
import tempfile
import shutil

def package_and_verify():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(project_dir)
    zip_filename = "ECG_Cardiac_Disease_Project_Final.zip"
    zip_path = os.path.join(parent_dir, zip_filename)

    # Exclusions
    exclude_dirs = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv", ".idea", ".vscode"}
    exclude_extensions = {".pyc", ".pyo", ".pyd", ".tmp"}

    print("=" * 65)
    print("      PROJECT PACKAGING & VERIFICATION PIPELINE")
    print("=" * 65)
    print(f"Source Directory: {project_dir}")
    print(f"Target Archive:  {zip_path}")

    # Remove existing zip if present
    if os.path.exists(zip_path):
        os.remove(zip_path)

    # Root folder name inside archive
    archive_root = "ECG_Cardiac_Disease_Project"

    included_files = []
    print("\n[1/3] Archiving project files...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(project_dir):
            # Filter directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs]

            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in exclude_extensions or file == zip_filename:
                    continue

                abs_file_path = os.path.join(root, file)
                rel_path = os.path.relpath(abs_file_path, project_dir)
                archive_arcname = os.path.join(archive_root, rel_path)

                zipf.write(abs_file_path, archive_arcname)
                included_files.append(rel_path)

    zip_size_bytes = os.path.getsize(zip_path)
    zip_size_mb = zip_size_bytes / (1024 * 1024)
    print(f"\n[2/3] Archive created successfully!")
    print(f"  Total Files Archived: {len(included_files)}")
    print(f"  Archive Size:         {zip_size_mb:.2f} MB ({zip_size_bytes:,} bytes)")
    print(f"  Archive File Path:    {zip_path}")

    # [3/3] Verification by test extraction
    print("\n[3/3] Verifying archive integrity via test extraction...")
    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(zip_path, "r") as zipf:
            zipf.extractall(temp_dir)

        extracted_root = os.path.join(temp_dir, archive_root)
        
        # Check critical files
        critical_checks = [
            "app.py",
            "predict.py",
            "evaluate_model.py",
            "requirements.txt",
            "README.md",
            "DATASET_README.md",
            "run_app.bat",
            os.path.join("models", "ecg_federated_weighted_best.pth"),
            "X_test.npy",
            "y_test.npy",
            os.path.join("medical_docs", "ecg_classes.txt"),
            os.path.join("medical_docs", "heart_health.txt"),
            os.path.join("rag", "retriever.py"),
            os.path.join("rag", "answer_generator.py"),
            os.path.join("results", "metrics.json"),
            os.path.join("results", "confusion_matrix.png"),
            os.path.join("tests", "test_system.py")
        ]

        all_present = True
        for rel_check in critical_checks:
            full_check_path = os.path.join(extracted_root, rel_check)
            if not os.path.exists(full_check_path):
                print(f"  FAILED: Missing critical file {rel_check}")
                all_present = False
            else:
                sz = os.path.getsize(full_check_path)
                print(f"  [OK] {rel_check:<35} ({sz:>8,} bytes)")

        if all_present:
            print("\nVerification Passed! Archive is complete, valid, and fully self-contained.")
        else:
            print("\nVerification Failed! One or more critical files missing.")

    print("=" * 65)
    return zip_path, zip_size_mb, len(included_files)

if __name__ == "__main__":
    package_and_verify()
