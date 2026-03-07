from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np

IMG_SIZE = (128,128)

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    ".",
    classes=['messi','ronaldo'],
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    ".",
    classes=['messi','ronaldo'],
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)


def build_model():
    model = keras.Sequential([
        keras.layers.Input(shape=(128,128,3)),
        keras.layers.Conv2D(32,(3,3),activation='relu'),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64,(3,3),activation='relu'),
        keras.layers.MaxPooling2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(128,activation='relu'),
        keras.layers.Dense(2,activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# Hyper-parameter configurations
experiments = [
    {"epochs":10, "batch":32},
    {"epochs":20, "batch":32},
    {"epochs":10, "batch":64}
]

best_accuracy = 0
best_model = None


for exp in experiments:

    print("\nRunning experiment:", exp)

    train_data.batch_size = exp["batch"]
    val_data.batch_size = exp["batch"]

    model = build_model()

    history = model.fit(
        train_data,
        epochs=exp["epochs"],
        validation_data=val_data
    )

    loss, accuracy = model.evaluate(val_data)

    print("Validation accuracy:", accuracy)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model


print("\nBest validation accuracy:", best_accuracy)

best_model.save("player_classifier.h5")

print("Best model saved as player_classifier.h5")