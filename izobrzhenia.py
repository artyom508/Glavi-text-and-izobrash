import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import kagglehub
import shutil
from PIL import Image

# 1. Загрузка датасета через kagglehub
print("Загрузка датасета с Kaggle...")
path = kagglehub.dataset_download("chetankv/dogs-cats-images")
print(f"Датасет загружен в: {path}")

# 2. Подсчёт количества изображений по классам
train_path = os.path.join(path, "training_set/training_set")
cats = len(os.listdir(os.path.join(train_path, "cats")))
dogs = len(os.listdir(os.path.join(train_path, "dogs")))
print(f"Кошек: {cats}, Собак: {dogs}")

# 3. Визуализация пяти случайных изображений
plt.figure(figsize=(12, 6))
for i, class_name in enumerate(["cats", "dogs"]):
    folder = os.path.join(train_path, class_name)
    files = os.listdir(folder)[:5]
    for j, file in enumerate(files):
        img_path = os.path.join(folder, file)
        img = Image.open(img_path)
        plt.subplot(2, 5, i*5 + j + 1)
        plt.imshow(img)
        plt.title(class_name)
        plt.axis("off")
plt.suptitle("Примеры изображений кошек и собак")
plt.tight_layout()
plt.savefig("dogs_cats_samples.png")
plt.show()

# 4. Баланс классов – гистограмма
plt.figure(figsize=(6,4))
sns.barplot(x=["cats", "dogs"], y=[cats, dogs])
plt.title("Распределение изображений по классам")
plt.ylabel("Количество")
plt.savefig("class_balance.png")
plt.show()
