import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import tensorflow as tf
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

print(tf.__version__)

# Define directories for positive and negative images
positive_dir = Path(r'C:\Users\APT-008\Downloads\DD_CNN\Positive')
negative_dir = Path(r'C:\Users\APT-008\Downloads\DD_CNN\Positive')

# Check if the directories exist
print(positive_dir.exists())  
print(negative_dir.exists())  
# Function to create DataFrame from image directory
def generate_df(image_dir, label):
    filepaths = pd.Series(list(image_dir.glob('*.jpg')), name='Filepath').astype(str)
    labels = pd.Series(label, name='Label', index=filepaths.index)
    df = pd.concat([filepaths, labels], axis=1)
    return df

# Create DataFrame for POSITIVE and NEGATIVE images
positive_df = generate_df(positive_dir, label="POSITIVE")
negative_df = generate_df(negative_dir, label="NEGATIVE")

# Combine the data into one DataFrame and shuffle it
all_df = pd.concat([positive_df, negative_df], axis=0).sample(frac=1.0, random_state=1).reset_index(drop=True)

# Display data overview
print(f"positive_df overview: \n{positive_df.head()}\n")
print(f"negative_df overview: \n{negative_df.head()}\n")
print(f"Data Overview:\n{all_df.head()}\n")
print(f"Number of samples per class:\n{all_df['Label'].value_counts()}\n")

# Check number of images in each class
print(f"Number of positive images: {len(positive_df)}")
print(f"Number of negative images: {len(negative_df)}")

# Split data into training, validation, and test sets
train_val_df, test_df = train_test_split(all_df, train_size=0.7, shuffle=True, random_state=1)
train_df, val_df = train_test_split(train_val_df, train_size=0.8, shuffle=True, random_state=1)


# Print class distribution for each set
print("Train set class distribution:\n", train_df['Label'].value_counts())
print("Validation set class distribution:\n", val_df['Label'].value_counts())
print("Test set class distribution:\n", test_df['Label'].value_counts())

# Save split data into CSV files
train_df.to_csv(r'C:\Users\APT-008\Downloads\DD_CNN\train_data.csv', index=False)
val_df.to_csv(r'C:\Users\APT-008\Downloads\DD_CNN\valid_data.csv', index=False)
test_df.to_csv(r'C:\Users\APT-008\Downloads\DD_CNN\test_data.csv', index=False)


# Verify the contents of saved CSV files
print(pd.read_csv('train_data.csv').head())
print(pd.read_csv('valid_data.csv').head())
print(pd.read_csv('test_data.csv').head())


train_df = pd.read_csv(r'C:\Users\APT-008\Downloads\DD_CNN\train_data.csv')  
val_df = pd.read_csv(r'C:\Users\APT-008\Downloads\DD_CNN\valid_data.csv')      
test_df = pd.read_csv(r'C:\Users\APT-008\Downloads\DD_CNN\test_data.csv')    

# ImageDataGenerator with augmentation for training set and rescaling for validation/test set
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)
# Image data generators for train, validation, and test sets
train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='Filepath',
    y_col='Label',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)
validation_generator = val_test_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col='Filepath',
    y_col='Label',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)
test_generator = val_test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col='Filepath',
    y_col='Label',
    target_size=(224, 224),
    batch_size=128,
    class_mode='categorical',
    shuffle=False
)
# Define a simple custom CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    
    Dense(2, activation='softmax')  # Binary classification: Positive (Cracked) vs Negative (Non-cracked)
])
# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks for learning rate adjustment and early stopping
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.00001)
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=5,  
    callbacks=[reduce_lr, early_stopping],
    verbose=1
)

# Evaluate the model on the test data
evaluation = model.evaluate(test_generator)
print(f"Test Loss: {evaluation[0]}")
print(f"Test Accuracy: {evaluation[1]}")

plt.figure(figsize=(12, 6))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='orange')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()


# Reset the test_generator so that predictions start from the beginning
test_generator.reset()

# Predict the class probabilities on the test data
Y_pred = model.predict(test_generator, steps=test_generator.samples // test_generator.batch_size, verbose=1)

# Convert probabilities to class labels
y_pred = np.argmax(Y_pred, axis=1)

# Get the true labels
y_true = test_generator.classes

# Map the class indices to actual class labels (from the generator)
class_labels = list(test_generator.class_indices.keys())

# Function to visualize an image and display the predicted label
def plot_test_image(index, generator, y_true, y_pred, class_labels):
    # Load the image file from the test set
    img_path = generator.filepaths[index]
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0

    # Plot the image
    plt.imshow(img_array)
    plt.axis('off')

    # Get the true and predicted class labels
    true_label = class_labels[y_true[index]]
    predicted_label = class_labels[y_pred[index]]

    # Add the title with the true and predicted labels
    plt.title(f"True: {true_label}, Predicted: {predicted_label}")
    plt.show()

# Example: Plot the first 5 images and their predicted labels
for i in range(5):
    plot_test_image(i, test_generator, y_true, y_pred, class_labels)

# Save the trained model
model.save('scd_model_cnn.h5')