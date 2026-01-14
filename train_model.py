import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import os
import config


train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(rescale=1./255)

print("Building the CNN model...")

model = Sequential([

    Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Flatten(),

    Dense(1024, activation='relu'),
    Dropout(0.5),

    Dense(7, activation='softmax')
])


model.summary()

# 3. Compile the Model
print("Compiling the model...")
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 4. Train the Model
print(f"Starting training for {config.EPOCHS} epochs...")

# Callbacks for better training
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001)


history = model.fit(
    train_generator,
    steps_per_epoch=max(1, train_generator.samples // config.BATCH_SIZE),
    epochs=config.EPOCHS,
    validation_data=validation_generator,
    validation_steps=max(1, validation_generator.samples // config.BATCH_SIZE),
    callbacks=[early_stopping, reduce_lr]
)

# 5. Save the Trained Model 
print(f"Saving the trained model to '{config.MODEL_SAVE_PATH}'...")

if not os.path.exists(config.MODEL_SAVE_PATH):
    os.makedirs(config.MODEL_SAVE_PATH)

model_json = model.to_json()
with open(os.path.join(config.MODEL_SAVE_PATH, "model.json"), "w") as json_file:
    json_file.write(model_json)

model.save_weights(os.path.join(config.MODEL_SAVE_PATH, "model.weights.h5"))

print("Model saved successfully.")