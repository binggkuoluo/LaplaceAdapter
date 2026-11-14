import os

# Set source folder path
source_dir = './data/iNaturalist-data/iNaturalist'

# Get list of all files in the folder
files = os.listdir(source_dir)

# Initialize counter
counter = 0

# Iterate through all files in the folder
for file in files:
    # Construct full file path
    file_path = os.path.join(source_dir, file)

    # Check if it's a file (exclude directories)
    if os.path.isfile(file_path):
        # Check if the file is an image (extensions can be adjusted as needed)
        if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
            # Create new filename
            new_filename = f"{counter}.jpg"
            new_file_path = os.path.join(source_dir, new_filename)

            # Rename the file
            os.rename(file_path, new_file_path)

            # Increment counter
            counter += 1

print(f"All images have been renamed and processed. Total processed: {counter} images.")