from imagenet_dataset import imagenet_classes, imagenet_templates
import random
from transformers import AutoProcessor
import numpy as np
import os

save_path = "./text_cali"
os.makedirs(save_path, exist_ok=True)
processor = AutoProcessor.from_pretrained("google/siglip2-base-patch16-224")

for i, classname in enumerate(imagenet_classes):
    if i>=64:
        break

    idx = random.randint(0, 79)

    texts = [imagenet_templates[idx].format(classname)]
    # format with class
    inputs = processor(text=texts, padding="max_length", return_tensors="pt")
    texts = inputs.data['input_ids']
    s_path = f"{save_path}/{idx}.npy"
    print("save: ", s_path, texts.shape)
    np.save(s_path, texts.numpy())
