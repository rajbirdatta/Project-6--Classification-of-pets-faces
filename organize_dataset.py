# I have used Oxford-IIIT Pet Dataset. So to organise the images, i have used this code
import os
import shutil

source_folder = "images"

files = [f for f in os.listdir(source_folder)
         if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

total_files = len(files)
print(f"Total images found: {total_files}")

for i, filename in enumerate(files):

    name_without_ext = os.path.splitext(filename)[0]
    breed_name = "_".join(name_without_ext.split("_")[:-1])
    breed_folder = os.path.join(source_folder, breed_name)

    os.makedirs(breed_folder, exist_ok=True)

    shutil.move(
        os.path.join(source_folder, filename),
        os.path.join(breed_folder, filename)
    )

    if i % 200 == 0:
        print(f"Processed {i}/{total_files}")

print("Dataset organized successfully!")