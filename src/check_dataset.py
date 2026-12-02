import os
dataset_path = "../dataset/Chest X-Ray Images/chest_xray"

folders = ["train", "val", "test"]

for folder in folders:
    print("\n" + folder.upper())

    for category in ["NORMAL", "PNEUMONIA"]:

        path = os.path.join(dataset_path, folder, category)

        if os.path.exists(path):
            images = os.listdir(path)
            print(category, ":", len(images))
        else:
            print(category, ": Folder not found")