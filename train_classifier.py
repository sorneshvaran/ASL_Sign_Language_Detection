import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

data_dict = pickle.load(open('./data.pickle', 'rb'))

valid_data = []
valid_labels = []

# Ensure we only train on images where exactly 1 hand (42 features) was detected.
for i, item in enumerate(data_dict['data']):
    if len(item) == 63:
        valid_data.append(item)
        valid_labels.append(data_dict['labels'][i])

data = np.asarray(valid_data)
labels = np.asarray(valid_labels)

# Remove classes with too few samples for stratified split
from collections import Counter
class_counts = Counter(labels)
print("\nSamples per class:")
for cls in sorted(class_counts):
    print(f"  {cls:>8s}: {class_counts[cls]}")

min_samples = 2
valid_classes = {cls for cls, cnt in class_counts.items() if cnt >= min_samples}
mask = np.array([l in valid_classes for l in labels])
data = data[mask]
labels = labels[mask]

removed = set(class_counts) - valid_classes
if removed:
    print(f"\nRemoved classes with < {min_samples} samples: {removed}")

print(f"\nTraining on {len(data)} valid samples across {len(valid_classes)} classes...")

# Split into 80% training, 20% testing
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

model = RandomForestClassifier()
model.fit(x_train, y_train)

y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print('{}% of samples were classified correctly!'.format(round(score * 100, 2)))

# Save the trained model
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)