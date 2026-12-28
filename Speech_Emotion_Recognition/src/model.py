
import tensorflow as tf
from tensorflow.keras import layers, models


def build_emotion_cnn(input_shape=(40, 228, 1), num_classes=8):
    """
    Builds a CNN for speech emotion recognition.

    Input:
        MFCC features with shape (40, 228, 1)

    Output:
        Probabilities for 8 emotion classes.
    """

    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Convolution block 1
        layers.Conv2D(32, kernel_size=(3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # Convolution block 2
        layers.Conv2D(64, kernel_size=(3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.30),

        # Convolution block 3
        layers.Conv2D(128, kernel_size=(3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),

        # Convert feature maps into a feature vector
        layers.GlobalAveragePooling2D(),

        # Classification layers
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.40),

        # 8 emotion probabilities
        layers.Dense(num_classes, activation="softmax")
    ])

    return model


if __name__ == "__main__":
    model = build_emotion_cnn()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
