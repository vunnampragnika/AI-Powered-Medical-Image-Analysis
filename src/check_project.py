"""
Basic smoke tests for the Streamlit medical-image demo.
This script does not diagnose images or measure model accuracy. It checks that
files and Python dependencies required by the app are available.

Run from the project root:
    python src/check_project.py
"""

from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parent.parent

def report(label, ok, detail=""):
    status = "PASS" if ok else "CHECK"
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))

print("AI-Powered Medical Image Analysis Tool — project checks")
print(f"Project root: {ROOT}\n")

required_files = {
    "Streamlit app": ROOT / "app.py",
    "Authentication module": ROOT / "auth.py",
    "Evaluation script": ROOT / "src" / "evaluate_model.py",
}

for label, path in required_files.items():
    report(label, path.is_file(), str(path))

# Model name may differ depending on which training script was used.
model_candidates = [
    ROOT / "models" / "chest_xray_mobilenetv2_improved.keras",
    ROOT / "models" / "chest_xray_mobilenetv2.keras",
]
found_model = next((p for p in model_candidates if p.is_file()), None)
report(
    "Saved model",
    found_model is not None,
    str(found_model) if found_model else "No known .keras model found in models/",
)

dataset_root = ROOT / "dataset" / "Chest X-Ray Images" / "chest_xray"
test_root = dataset_root / "test"
report("Dataset test folder", test_root.is_dir(), str(test_root))

if test_root.is_dir():
    classes = sorted(p.name for p in test_root.iterdir() if p.is_dir())
    report("Two test classes", len(classes) == 2, ", ".join(classes) or "No class folders")
    for class_name in classes:
        files = [
            p for p in (test_root / class_name).rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        report(f"Images in {class_name}", len(files) > 0, f"{len(files)} image(s)")

print("\nDependency checks:")
for package, module in [
    ("TensorFlow", "tensorflow"),
    ("Streamlit", "streamlit"),
    ("Pillow", "PIL"),
    ("NumPy", "numpy"),
    ("OpenCV", "cv2"),
    ("scikit-learn", "sklearn"),
    ("matplotlib", "matplotlib"),
]:
    present = importlib.util.find_spec(module) is not None
    report(package, present)

print("\nNext manual tests in the Streamlit app:")
print("1. Upload one valid JPG/PNG X-ray and run prediction.")
print("2. Try a non-image file; the app should show a friendly error.")
print("3. Download a single-image report.")
print("4. Run predictions for two images, then export prediction history.")
print("5. Log out and verify protected pages/actions require login.")
print("\nNote: PASS only means a basic file/dependency check passed; it does not validate medical performance.")
