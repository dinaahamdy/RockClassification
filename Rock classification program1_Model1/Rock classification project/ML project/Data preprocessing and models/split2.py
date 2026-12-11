import os
import shutil
import random

# Define source and output directories
SOURCE_DIRECTION = r"C:\ML project\Raw equal data"
OUTPUT_DIR = r"C:\ML project\Raw equal data"

# Define train/test split ratio
train_split = 0.9
test_split = 0.1

# Set random seed for reproducibility
random.seed(123)

# Create main output folders
for folder in ["train", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

# Loop through each class folder in the source directory
for class_name in os.listdir(SOURCE_DIRECTION):
    class_path = os.path.join(SOURCE_DIRECTION, class_name)

    # Skip non-folder items
    if not os.path.isdir(class_path):
        continue

    # Shuffle images randomly
    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)
    train_end = int(train_split * total)

    train_images = images[:train_end]
    test_images = images[train_end:]

    # Move images to train/test folders
    for subset, subset_images in zip(["train", "test"], [train_images, test_images]):
        subset_dir = os.path.join(OUTPUT_DIR, subset, class_name)
        os.makedirs(subset_dir, exist_ok=True)

        for img in subset_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(subset_dir, img)
            shutil.copy(src, dst)

print("Done!")
print(f"New dataset structure created at: {OUTPUT_DIR}")
