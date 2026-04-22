import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
from disease_data import CLASS_NAMES

def build_model(num_classes):
    """
    Build a CNN model using MobileNetV2 for transfer learning.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freeze base model

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def train_model(data_dir, epochs=10):
    """
    Training script example. 
    Expects data_dir to contain subfolders for each class in CLASS_NAMES.
    """
    if not os.path.exists(data_dir):
        print(f"Directory {data_dir} not found. Please provide a valid dataset path.")
        return

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True
    )

    train_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='training',
        classes=CLASS_NAMES
    )

    val_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='validation',
        classes=CLASS_NAMES
    )

    model = build_model(len(CLASS_NAMES))
    
    # Train
    model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator
    )

    # Save
    model.save('plant_disease_model.keras')
    print("Model saved as plant_disease_model.keras")

if __name__ == "__main__":
    # Example usage:
    # train_model('path/to/dataset')
    print("This script is a blueprint for training. You need a dataset in the correct folder structure.")
    print(f"Required classes: {CLASS_NAMES}")
