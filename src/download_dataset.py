import os
import urllib.request
import zipfile
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")

DATASET_URL = "https://raw.githubusercontent.com/ravirajsinh45/manufacturing_defect_detection/master/casting_data.zip"
ALT_URLS = [
    "https://storage.googleapis.com/kaggle-data-sets/571081/1037868/bundle/archive.zip",
]

def download_dataset():
    os.makedirs(RAW_DIR, exist_ok=True)
    zip_path = os.path.join(RAW_DIR, "casting_data.zip")

    if os.path.exists(zip_path):
        print("Dataset zip already exists.")
        return zip_path

    for url in [DATASET_URL] + ALT_URLS:
        try:
            print(f"Downloading from {url}...")
            urllib.request.urlretrieve(url, zip_path)
            print("Download complete.")
            return zip_path
        except Exception as e:
            print(f"Failed: {e}")
            continue

    print("ERROR: Could not download dataset automatically.")
    print("Please download the 'Casting Product Image Data for Quality Inspection' dataset from:")
    print("https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product")
    print(f"Extract it to: {RAW_DIR}")
    return None


def extract_dataset(zip_path):
    extract_dir = os.path.join(RAW_DIR, "extracted")
    if os.path.exists(extract_dir):
        print("Already extracted.")
        return extract_dir

    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(extract_dir)
    print("Extraction complete.")
    return extract_dir


def find_image_dirs(root):
    ok_dirs = []
    def_dirs = []
    for dirpath, dirnames, filenames in os.walk(root):
        basename = os.path.basename(dirpath).lower()
        has_images = any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in filenames)
        if has_images:
            if 'ok' in basename:
                ok_dirs.append(dirpath)
            elif 'def' in basename:
                def_dirs.append(dirpath)
    return ok_dirs, def_dirs


def organize_dataset(extract_dir):
    train_ok = os.path.join(DATA_DIR, "train", "ok_front")
    train_def = os.path.join(DATA_DIR, "train", "def_front")
    test_ok = os.path.join(DATA_DIR, "test", "ok_front")
    test_def = os.path.join(DATA_DIR, "test", "def_front")

    existing_train_ok = len([f for f in os.listdir(train_ok) if f.endswith(('.jpg','.png'))]) if os.path.exists(train_ok) else 0
    if existing_train_ok > 10:
        print(f"Dataset already organized ({existing_train_ok} training OK images found).")
        return

    ok_dirs, def_dirs = find_image_dirs(extract_dir)

    train_ok_src = [d for d in ok_dirs if 'train' in d.lower()]
    train_def_src = [d for d in def_dirs if 'train' in d.lower()]
    test_ok_src = [d for d in ok_dirs if 'test' in d.lower()]
    test_def_src = [d for d in def_dirs if 'test' in d.lower()]

    def copy_images(src_dirs, dest_dir):
        os.makedirs(dest_dir, exist_ok=True)
        count = 0
        for src_dir in src_dirs:
            for f in os.listdir(src_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    shutil.copy2(os.path.join(src_dir, f), os.path.join(dest_dir, f))
                    count += 1
        return count

    n1 = copy_images(train_ok_src, train_ok)
    n2 = copy_images(train_def_src, train_def)
    n3 = copy_images(test_ok_src, test_ok)
    n4 = copy_images(test_def_src, test_def)

    print(f"Train OK: {n1}, Train Defective: {n2}")
    print(f"Test OK: {n3}, Test Defective: {n4}")

    if n1 == 0 and n2 == 0:
        if ok_dirs and def_dirs:
            from sklearn.model_selection import train_test_split
            for ok_dir in ok_dirs:
                files = [f for f in os.listdir(ok_dir) if f.lower().endswith(('.jpg','.png'))]
                train_f, test_f = train_test_split(files, test_size=0.2, random_state=42)
                for f in train_f:
                    shutil.copy2(os.path.join(ok_dir, f), os.path.join(train_ok, f))
                for f in test_f:
                    shutil.copy2(os.path.join(ok_dir, f), os.path.join(test_ok, f))
            for def_dir in def_dirs:
                files = [f for f in os.listdir(def_dir) if f.lower().endswith(('.jpg','.png'))]
                train_f, test_f = train_test_split(files, test_size=0.2, random_state=42)
                for f in train_f:
                    shutil.copy2(os.path.join(def_dir, f), os.path.join(train_def, f))
                for f in test_f:
                    shutil.copy2(os.path.join(def_dir, f), os.path.join(test_def, f))
            print("Split and organized from flat directories.")


if __name__ == "__main__":
    zip_path = download_dataset()
    if zip_path:
        extract_dir = extract_dataset(zip_path)
        organize_dataset(extract_dir)
