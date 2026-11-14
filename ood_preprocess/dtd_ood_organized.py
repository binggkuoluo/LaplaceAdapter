import os
import shutil

# Set source and destination directories
source_dir = '/root/autodl-tmp/LA/data/dtd-data'  # Use the original path directly
destination_dir = '/root/autodl-tmp/LA/data/dtd-ood'  # Destination folder path

# Check if destination folder exists, create it if it doesn't
if not os.path.exists(destination_dir):
    print(f"Destination folder {destination_dir} does not exist, creating...")
    os.makedirs(destination_dir)
else:
    print(f"Destination folder {destination_dir} already exists.")

# Initialize image counter
counter = 0

# Iterate through all subfolders and files in dtd-data folder
for root, dirs, files in os.walk(source_dir):
    print(f"Checking subfolder: {root}")  # Print current subfolder path
    for file in files:
        print(f"Checking file: {file}")  # Print each file name
        # Check if the file is an image (you can modify extensions based on your needs)
        if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
            # Create new filename
            new_filename = f"{counter}.jpg"
            source_path = os.path.join(root, file)
            destination_path = os.path.join(destination_dir, new_filename)

            # Copy the image to the new folder and rename it
            shutil.copy(source_path, destination_path)

            # Increment counter
            counter += 1
            print(f"Copied: {file} -> {new_filename}")

print(f"All images have been successfully copied and renamed to {destination_dir} folder. Total processed: {counter} images.")