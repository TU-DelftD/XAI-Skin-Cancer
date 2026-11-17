from pathlib import Path
from collections import Counter

DATA_DIR = Path("data")
MAX_FILES = 5


def check_directory(directory, level=0):
    indent = "    " * level

    files = sorted(f for f in directory.iterdir() if f.is_file())
    folders = sorted(f for f in directory.iterdir() if f.is_dir())

    print(f"{indent}📁 {directory.name}/")

    if files:
        extensions = Counter(f.suffix.lower() for f in files)

        print(f"{indent}    Total files: {len(files)}")
        print(f"{indent}    Extensions: {dict(extensions)}")

        for file in files[:MAX_FILES]:
            size_mb = file.stat().st_size / (1024 * 1024)
            print(f"{indent}    📄 {file.name} ({size_mb:.2f} MB)")

        if len(files) > MAX_FILES:
            print(f"{indent}    ... and {len(files) - MAX_FILES} more files")

    for folder in folders:
        check_directory(folder, level + 1)


if __name__ == "__main__":
    if not DATA_DIR.exists():
        print(f"❌ Directory '{DATA_DIR}' does not exist!")
    else:
        print("\n===== DATASET STRUCTURE =====\n")
        check_directory(DATA_DIR)