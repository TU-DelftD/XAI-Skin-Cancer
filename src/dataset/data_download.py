import kagglehub
import os

path = kagglehub.dataset_download(
    "surajghuwalewala/ham1000-segmentation-and-classification",
    output_dir="./data"
)

print("Dataset downloaded to:", path)
print("Files:", os.listdir(path))