from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torch

from PIL import Image
import numpy as np
import os

class ImageDataset(Dataset):
    def __init__(self, path, transform_list=None, id_map=None):
        self.path = path
        self.transforms =  None if transform_list is None else transforms.Compose(transform_list)
        self.files = self.load_files()
        self.id_map = id_map

    def load_files(self):
        files = []
        for file in os.listdir(self.path):
            if "jpg" in file or "JPG" in file or "png" in file or "PNG" in file:
                files.append(file)
        return files
    
    def __len__(self):
        return len(self.files)

    def get_id(self, file_name):
        #Get the file name
        file_name = file_name.split(".")[0]

        #When using the test dataset, we have a custom id map defined to find the original person in image with respect to train image
        if self.id_map:
            file_name = self.id_map[file_name]

        #Naming convention used follows
        #SSSCNNNpV.jpg
        # where NNN stands for the subject number
        # https://web-archive.southampton.ac.uk/www.gait.ecs.soton.ac.uk/database/stills.php3.html
        return file_name[-5:-2]
        
            
    def __getitem__(self, idx):
        #Get file path
        file_name = self.files[idx]

        file_path = os.path.join(self.path, file_name)

        #Open the image
        image = Image.open(file_path)
        image = np.array(image)

        #Get the image id
        image_id = self.get_id(file_name)

        #Apply transformations
        if self.transforms:
            image = self.transforms(image)

        return dict(image=image, id=image_id, path=file_path)