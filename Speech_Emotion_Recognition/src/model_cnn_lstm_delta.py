
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Dropout,
    Permute,
    TimeDistributed,
    Flatten,
    LSTM,
    Dense
)


def build_cnn_lstm_model(input_shape=(40, 228, 3), num_classes=8):

    inputs = Input(shape=input_shape)

    # Convolutional feature extraction
    x = Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.25)(x)

    x = Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.30)(x)

    x = Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = BatchNormalization()(x)

    # Prepare features as a time sequence
    x = Permute((2, 1, 3))(x)
    x = TimeDistributed(Flatten())(x)

    # Learn temporal relationships
    x = LSTM(64)(x)

    # Classification layers
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.40)(x)

    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs)

    return model


if __name__ == "__main__":

    model = build_cnn_lstm_model()

    model.summary()

    print("\nModel created successfully!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
