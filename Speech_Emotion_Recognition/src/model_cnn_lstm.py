
import tensorflow as tf
from tensorflow.keras import layers, models


def build_emotion_cnn_lstm(
    input_shape=(40, 228, 1),
    num_classes=8
):
    model = models.Sequential(name="Emotion_CNN_LSTM")

    # Input
    model.add(layers.Input(shape=input_shape))

    # CNN Block 1
    model.add(layers.Conv2D(
        32, (3, 3), padding="same", activation="relu"
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # CNN Block 2
    model.add(layers.Conv2D(
        64, (3, 3), padding="same", activation="relu"
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.30))

    # CNN Block 3
    model.add(layers.Conv2D(
        128, (3, 3), padding="same", activation="relu"
    ))
    model.add(layers.BatchNormalization())

    # Convert CNN features into time sequences
    model.add(layers.Permute((2, 1, 3)))
    model.add(layers.TimeDistributed(layers.Flatten()))

    # LSTM: learn temporal patterns
    model.add(layers.LSTM(64, return_sequences=False))

    # Classification
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.40))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


if __name__ == "__main__":
    model = build_emotion_cnn_lstm()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
