import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load images from folder and assign label
def load_images(folder, label, size=(64, 64), limit=1000):
    data = []
    labels = []
    count = 0
    print(f"Loading from {folder}...")
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, size)
            data.append(img.flatten())
            labels.append(label)
            count += 1
            if count >= limit:
                break
    print(f"Loaded {count} images from {folder}")
    return data, labels

# Load cat and dog images
cat_data, cat_labels = load_images("data/Cat", 0)
dog_data, dog_labels = load_images("data/Dog", 1)

# Combine and convert to arrays
X = np.array(cat_data + dog_data)
y = np.array(cat_labels + dog_labels)

print("Total images loaded:", X.shape)

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train SVM
print("Training SVM...")
model = SVC(kernel="linear")
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
acc = accuracy_score(y_test, predictions)
print("Accuracy:", acc)
