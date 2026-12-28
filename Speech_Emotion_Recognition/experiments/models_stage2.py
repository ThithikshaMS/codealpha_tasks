"""Stage 2 Keras 3 architectures with strict mask propagation and zero padding leakage.

All custom layers are registered as serializable so saved `.keras` models reload cleanly.
"""

from __future__ import annotations

import keras
from keras import layers, ops, regularizers
import numpy as np


@keras.saving.register_keras_serializable(package="ser_stage2")
class MaskDownsample(layers.Layer):
    """Exact floor-length downsampling of a boolean/float time mask (B, T) -> (B, T // factor)."""

    def __init__(self, factor: int = 2, **kwargs):
        super().__init__(**kwargs)
        if factor < 1:
            raise ValueError(f"factor must be >= 1, got {factor}")
        self.factor = int(factor)

    def call(self, inputs):
        mask_bool = ops.cast(inputs, "bool")
        t_in = ops.shape(mask_bool)[1]
        t_out = t_in // self.factor
        valid_len = ops.sum(ops.cast(mask_bool, "int32"), axis=1)
        out_len = valid_len // self.factor
        positions = ops.arange(t_out, dtype="int32")[None, :]
        return positions < out_len[:, None]

    def compute_output_shape(self, input_shape):
        t_out = None if input_shape[1] is None else input_shape[1] // self.factor
        return (input_shape[0], t_out)

    def get_config(self):
        cfg = super().get_config()
        cfg["factor"] = self.factor
        return cfg


@keras.saving.register_keras_serializable(package="ser_stage2")
class ApplyTimeMask(layers.Layer):
    """Zero out padded timesteps of a 4D tensor (B, F, T, C) using mask (B, T)."""

    def call(self, inputs):
        x, mask = inputs
        mask_f = ops.cast(mask, x.dtype)
        return x * mask_f[:, None, :, None]

    def compute_output_shape(self, input_shape):
        return input_shape[0]


@keras.saving.register_keras_serializable(package="ser_stage2")
class MaskedSpecAugment(layers.Layer):
    """Lightweight on-the-fly SpecAugment + Gaussian noise during training only."""

    def __init__(
        self,
        freq_mask_param: int = 8,
        time_mask_param: int = 28,
        noise_std: float = 0.05,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.freq_mask_param = int(freq_mask_param)
        self.time_mask_param = int(time_mask_param)
        self.noise_std = float(noise_std)
        self.seed_gen = keras.random.SeedGenerator(42)

    def call(self, inputs, training=None):
        x, mask = inputs
        mask_f = ops.cast(mask, x.dtype)
        if not training:
            return x * mask_f[:, None, :, None]

        # Additive mild Gaussian noise on valid frames only
        if self.noise_std > 0.0:
            noise = keras.random.normal(
                shape=ops.shape(x), mean=0.0, stddev=self.noise_std, seed=self.seed_gen
            )
            x = x + ops.cast(noise, x.dtype)

        shape = ops.shape(x)
        batch_size, n_freq, n_time = shape[0], shape[1], shape[2]

        # One random frequency mask shared per sample
        if self.freq_mask_param > 0:
            f_len = keras.random.randint((batch_size, 1), 0, self.freq_mask_param + 1, seed=self.seed_gen)
            f_max_start = ops.maximum(n_freq - f_len, 1)
            f_rand = keras.random.uniform((batch_size, 1), 0.0, 1.0, seed=self.seed_gen)
            f0 = ops.cast(f_rand * ops.cast(f_max_start, "float32"), "int32")
            f_idx = ops.arange(n_freq, dtype="int32")[None, :]
            f_keep = ops.cast((f_idx < f0) | (f_idx >= (f0 + f_len)), x.dtype)
            x = x * f_keep[:, :, None, None]

        # One random time mask per sample (never exceeds valid length)
        if self.time_mask_param > 0:
            valid_len = ops.sum(ops.cast(mask, "int32"), axis=1, keepdims=True)
            t_max = ops.minimum(self.time_mask_param, ops.maximum(valid_len // 4, 1))
            t_rand_len = keras.random.uniform((batch_size, 1), 0.0, 1.0, seed=self.seed_gen)
            t_len = ops.cast(t_rand_len * ops.cast(t_max + 1, "float32"), "int32")
            t_max_start = ops.maximum(valid_len - t_len, 1)
            t_rand_start = keras.random.uniform((batch_size, 1), 0.0, 1.0, seed=self.seed_gen)
            t0 = ops.cast(t_rand_start * ops.cast(t_max_start, "float32"), "int32")
            t_idx = ops.arange(n_time, dtype="int32")[None, :]
            t_keep = ops.cast((t_idx < t0) | (t_idx >= (t0 + t_len)), x.dtype)
            x = x * t_keep[:, None, :, None]

        return x * mask_f[:, None, :, None]

    def compute_output_shape(self, input_shape):
        return input_shape[0]

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            freq_mask_param=self.freq_mask_param,
            time_mask_param=self.time_mask_param,
            noise_std=self.noise_std,
        )
        return cfg


@keras.saving.register_keras_serializable(package="ser_stage2")
class FreqPoolToSequence(layers.Layer):
    """Pool (B, F, T, C) across frequency axis -> time sequence (B, T, D)."""

    def __init__(self, mode: str = "mean", **kwargs):
        super().__init__(**kwargs)
        if mode not in ("mean", "mean_max"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode

    def call(self, x):
        # x: (B, F, T, C) -> transpose to (B, T, F, C)
        x_t = ops.transpose(x, (0, 2, 1, 3))
        mean_f = ops.mean(x_t, axis=2)
        if self.mode == "mean":
            return mean_f
        max_f = ops.max(x_t, axis=2)
        return ops.concatenate([mean_f, max_f], axis=-1)

    def compute_output_shape(self, input_shape):
        mult = 2 if self.mode == "mean_max" else 1
        c = None if input_shape[3] is None else input_shape[3] * mult
        return (input_shape[0], input_shape[2], c)

    def get_config(self):
        cfg = super().get_config()
        cfg["mode"] = self.mode
        return cfg


@keras.saving.register_keras_serializable(package="ser_stage2")
class MaskedTemporalMeanStdPooling(layers.Layer):
    """Exact masked temporal mean + std pooling over (B, T, D) using boolean mask (B, T)."""

    def call(self, inputs):
        seq, mask = inputs
        mask_f = ops.cast(mask, seq.dtype)[:, :, None]
        denom = ops.maximum(ops.sum(mask_f, axis=1), 1e-8)
        mean = ops.sum(seq * mask_f, axis=1) / denom
        diff_sq = ops.square(seq - mean[:, None, :]) * mask_f
        var = ops.sum(diff_sq, axis=1) / denom
        std = ops.sqrt(ops.maximum(var, 0.0) + 1e-6)
        return ops.concatenate([mean, std], axis=-1)

    def compute_output_shape(self, input_shape):
        seq_shape = input_shape[0]
        d = None if seq_shape[2] is None else seq_shape[2] * 2
        return (seq_shape[0], d)


@keras.saving.register_keras_serializable(package="ser_stage2")
class MaskedAttentionPooling(layers.Layer):
    """Additive attention pooling over (B, T, D) with exact zero weight on padded frames."""

    def __init__(self, attn_units: int = 32, **kwargs):
        super().__init__(**kwargs)
        self.attn_units = int(attn_units)

    def build(self, input_shape):
        d = int(input_shape[0][-1])
        self.W = self.add_weight(shape=(d, self.attn_units), initializer="glorot_uniform", name="attn_W")
        self.b = self.add_weight(shape=(self.attn_units,), initializer="zeros", name="attn_b")
        self.v = self.add_weight(shape=(self.attn_units, 1), initializer="glorot_uniform", name="attn_v")
        super().build(input_shape)

    def call(self, inputs):
        seq, mask = inputs
        mask_bool = ops.cast(mask, "bool")
        mask_f = ops.cast(mask_bool, seq.dtype)[:, :, None]

        # Additive attention scores: (B, T, 1)
        hidden = ops.tanh(ops.matmul(seq, self.W) + self.b)
        scores = ops.matmul(hidden, self.v)
        neg_inf = ops.cast(-1e9, scores.dtype)
        masked_scores = ops.where(mask_bool[:, :, None], scores, neg_inf)

        weights = ops.softmax(masked_scores, axis=1)
        # Hard-zero padded slots and renormalize for numerical safety
        weights = weights * mask_f
        denom = ops.maximum(ops.sum(weights, axis=1, keepdims=True), 1e-8)
        weights = weights / denom

        return ops.sum(seq * weights, axis=1)

    def compute_output_shape(self, input_shape):
        seq_shape = input_shape[0]
        return (seq_shape[0], seq_shape[2])

    def get_config(self):
        cfg = super().get_config()
        cfg["attn_units"] = self.attn_units
        return cfg


def _masked_conv_block(x, mask, filters: int, dropout_rate: float, l2_reg: float, name: str):
    """Conv2D -> BN -> ReLU -> zero padded frames -> MaxPool(2,2) -> downsample mask -> SpatialDropout2D."""
    x = layers.Conv2D(
        filters,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(l2_reg),
        name=f"{name}_conv",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    x = ApplyTimeMask(name=f"{name}_prepool_mask")([x, mask])
    x = layers.MaxPooling2D(pool_size=(2, 2), name=f"{name}_pool")(x)
    next_mask = MaskDownsample(factor=2, name=f"{name}_mask_ds")(mask)
    x = ApplyTimeMask(name=f"{name}_postpool_mask")([x, next_mask])
    if dropout_rate > 0.0:
        x = layers.SpatialDropout2D(dropout_rate, name=f"{name}_sdrop")(x)
    return x, next_mask


def build_logmel_cnn(
    n_mels: int = 64,
    max_frames: int = 511,
    num_classes: int = 8,
    l2_reg: float = 1e-4,
    use_spec_augment: bool = True,
) -> keras.Model:
    """Compact Log-Mel 2D CNN with strict mask propagation and masked mean+std temporal pooling."""
    spec_in = layers.Input(shape=(n_mels, max_frames, 1), name="log_mel_input")
    mask_in = layers.Input(shape=(max_frames,), dtype="bool", name="mask_input")

    if use_spec_augment:
        x = MaskedSpecAugment(freq_mask_param=8, time_mask_param=28, noise_std=0.05, name="spec_augment")(
            [spec_in, mask_in]
        )
    else:
        x = ApplyTimeMask(name="input_mask")([spec_in, mask_in])

    x, m = _masked_conv_block(x, mask_in, filters=16, dropout_rate=0.15, l2_reg=l2_reg, name="b1")
    x, m = _masked_conv_block(x, m, filters=32, dropout_rate=0.20, l2_reg=l2_reg, name="b2")
    x, m = _masked_conv_block(x, m, filters=64, dropout_rate=0.25, l2_reg=l2_reg, name="b3")

    # Pool frequency axis cleanly (64 mean + 64 max -> 128 per timestep)
    seq = FreqPoolToSequence(mode="mean_max", name="freq_pool")(x)
    # Exact masked temporal mean + std pooling (256 features; padded frames have ZERO weight)
    pooled = MaskedTemporalMeanStdPooling(name="masked_temporal_pool")([seq, m])

    z = layers.LayerNormalization(name="head_ln")(pooled)
    z = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2_reg), name="head_dense")(z)
    z = layers.Dropout(0.35, name="head_drop")(z)
    out = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(z)

    return keras.Model(inputs=[spec_in, mask_in], outputs=out, name="Stage2_LogMel_CNN")


def build_cnn_bigru_attention(
    n_mels: int = 64,
    max_frames: int = 511,
    num_classes: int = 8,
    l2_reg: float = 1e-4,
    use_spec_augment: bool = True,
) -> keras.Model:
    """Compact CNN + Bidirectional GRU + Masked Attention Pooling."""
    spec_in = layers.Input(shape=(n_mels, max_frames, 1), name="log_mel_input")
    mask_in = layers.Input(shape=(max_frames,), dtype="bool", name="mask_input")

    if use_spec_augment:
        x = MaskedSpecAugment(freq_mask_param=8, time_mask_param=28, noise_std=0.05, name="spec_augment")(
            [spec_in, mask_in]
        )
    else:
        x = ApplyTimeMask(name="input_mask")([spec_in, mask_in])

    x, m = _masked_conv_block(x, mask_in, filters=16, dropout_rate=0.15, l2_reg=l2_reg, name="b1")
    x, m = _masked_conv_block(x, m, filters=32, dropout_rate=0.20, l2_reg=l2_reg, name="b2")
    x, m = _masked_conv_block(x, m, filters=48, dropout_rate=0.25, l2_reg=l2_reg, name="b3")

    # Compact frequency mean pooling -> (B, 63, 48)
    seq = FreqPoolToSequence(mode="mean", name="freq_pool")(x)
    seq = layers.LayerNormalization(name="seq_ln")(seq)

    # Pass explicit mask to Bidirectional GRU so padded frames do not update states
    gru_out = layers.Bidirectional(
        layers.GRU(40, return_sequences=True, dropout=0.25, recurrent_dropout=0.0),
        name="bigru",
    )(seq, mask=m)

    # Concatenate masked attention pooling (80) + masked mean/std pooling (160)
    attn_vec = MaskedAttentionPooling(attn_units=32, name="masked_attn_pool")([gru_out, m])
    mean_std = MaskedTemporalMeanStdPooling(name="masked_mean_std_pool")([gru_out, m])
    pooled = layers.Concatenate(name="pool_concat")([attn_vec, mean_std])

    z = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2_reg), name="head_dense")(pooled)
    z = layers.Dropout(0.35, name="head_drop")(z)
    out = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(z)

    return keras.Model(inputs=[spec_in, mask_in], outputs=out, name="Stage2_CNN_BiGRU_Attention")


def check_mask_invariance(model: keras.Model, X_batch: np.ndarray, mask_batch: np.ndarray) -> float:
    """Verify padded inputs cannot affect model outputs at inference time."""
    rng = np.random.default_rng(42)
    X_alt = X_batch.copy()
    pad_positions = ~mask_batch[:, None, :, None]
    noise = rng.uniform(-50.0, 50.0, size=X_alt.shape).astype(np.float32)
    X_alt = np.where(pad_positions, noise, X_alt)

    p1 = model.predict([X_batch, mask_batch], verbose=0)
    p2 = model.predict([X_alt, mask_batch], verbose=0)
    return float(np.max(np.abs(p1 - p2)))
