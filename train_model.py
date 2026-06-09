import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json
import os

# --- 1. Define Constants ---
DATASET_PATH = 'Indian_Sign_Language_Alphabet_Dataset/'
MODEL_SAVE_PATH = 'isl_alphabet_model.h5'
LABELS_SAVE_PATH = 'class_labels.json'

IMAGE_SIZE = (64, 64)  # Resize all images to this
BATCH_SIZE = 32
EPOCHS = 20

# --- 2. Load Data ---
# Use ImageDataGenerator to load images from folders.
# It automatically labels them based on the folder name.
# We also split the data into 80% training and 20% validation.
datagen = ImageDataGenerator(
    rescale=1./255,           # Normalize pixel values to [0, 1]
    validation_split=0.2,     # Hold back 20% for validation
    rotation_range=10,        # Augment data slightly
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=False,    # Don't flip, as it might change the sign's meaning
    fill_mode='nearest'
)

train_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical', # For multi-class classification
    subset='training',        # Specify this is the training set
    color_mode='rgb'          # The images are in color
)

validation_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',      # Specify this is the validation set
    color_mode='rgb'
)

# --- 3. Build the CNN Model ---
model = Sequential([
    # Layer 1
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
    MaxPooling2D((2, 2)),
    
    # Layer 2
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    # Layer 3
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    # Flatten the results to feed into a dense network
    Flatten(),
    
    # Dense Layer
    Dense(128, activation='relu'),
    Dropout(0.5),  # Dropout for regularization
    
    # Output Layer
    # train_generator.num_classes will be 26 (for A-Z)
    Dense(train_generator.num_classes, activation='softmax')
])

model.summary()

# --- 4. Compile the Model ---
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- 5. Train the Model ---
print("Starting training...")
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.n // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=validation_generator,
    validation_steps=validation_generator.n // BATCH_SIZE
)

# --- 6. Save the Model and Labels ---
print(f"Training complete. Saving model to {MODEL_SAVE_PATH}...")
model.save(MODEL_SAVE_PATH)

# Save the class labels (e.g., {'a': 0, 'b': 1, ...})
# We need to invert it for our app (e.g., {0: 'a', 1: 'b', ...})
labels = {v: k for k, v in train_generator.class_indices.items()}

with open(LABELS_SAVE_PATH, 'w') as f:
    json.dump(labels, f)

print(f"Labels saved to {LABELS_SAVE_PATH}")
print("Done.")