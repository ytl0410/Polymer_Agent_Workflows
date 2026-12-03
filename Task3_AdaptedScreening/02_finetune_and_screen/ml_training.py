"""Select a training duration, then refit every supplemental row on CPU."""

import argparse
import json
from pathlib import Path

from ml_runtime import configure_tensorflow

import numpy as np
import pandas as pd


def build_dropout_model(baseline, rate=0.1, seed=42):
    """Insert Dropout after hidden depths 2 and 4, preserving pretrained weights."""
    import tensorflow as tf
    dense = [layer for layer in baseline.layers if isinstance(layer, tf.keras.layers.Dense)]
    expected = {f"{branch}{depth}" for branch in "ABCDEFGHIJKL" for depth in range(2, 7)}
    if {layer.name for layer in dense} != expected or baseline.output_shape[-1] != 12:
        raise ValueError("Expected the project's original 12-branch FNN")
    if any(isinstance(layer, tf.keras.layers.Dropout) for layer in baseline.layers):
        raise ValueError("Initialize from the immutable original model, not a previous fine-tune")

    def clone(layer):
        copied = layer.__class__.from_config(layer.get_config())
        if isinstance(layer, tf.keras.layers.Dense) and layer.name[-1] in ("2", "4"):
            offset = 10 * "ABCDEFGHIJKL".index(layer.name[0]) + int(layer.name[-1])
            return tf.keras.Sequential([
                copied, tf.keras.layers.Dropout(rate, seed=seed + offset, name=f"{layer.name}_dropout")
            ], name=layer.name)
        return copied

    # clone_function works with both the older Keras and Keras 3.
    model = tf.keras.models.clone_model(baseline, clone_function=clone)
    for layer in baseline.layers:
        if layer.get_weights():
            model.get_layer(layer.name).set_weights(layer.get_weights())
    model.trainable = True
    if model.count_params() != baseline.count_params():
        raise RuntimeError("Dropout insertion changed the parameter count")
    if sum(int(np.prod(weight.shape)) for weight in model.trainable_weights) != model.count_params():
        raise RuntimeError("All pretrained parameters must remain trainable")
    return model


def features(smiles, prop):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    if prop == "Tg":
        from eg_calibration.scripts.featurize_morgan_frequency import MorganFrequencyFeaturizer
        return MorganFrequencyFeaturizer(Path(__file__).parent / "eg_calibration/assets").transform(smiles)
    return np.asarray([
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), radius=3, nBits=1024)
        for s in smiles
    ], dtype=np.float32)


def member_predictions(model, x):
    name = model.inputs[0].name.split(":")[0]
    return np.concatenate([
        np.asarray(model({name: x[i:i+32]}, training=False)) for i in range(0, len(x), 32)
    ])


def train(prop, rows_path, baseline_path, output, config):
    tf, threads = configure_tensorflow()
    tf.keras.utils.set_random_seed(config["seed"])
    tf.config.experimental.enable_op_determinism()
    rows = pd.read_csv(rows_path)
    x = features(rows.Smiles.tolist(), prop)
    y = rows.label.to_numpy(dtype=np.float32).reshape(-1, 1)
    if len(rows) < 5 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("At least five finite, valid supplemental rows are required")
    targets = np.repeat(y, 12, axis=1)
    output.mkdir(parents=True, exist_ok=False)

    def fresh_model():
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(config["seed"])
        baseline = tf.keras.models.load_model(baseline_path, compile=False)
        if baseline.input_shape[-1] != x.shape[1]:
            raise ValueError("Feature dimension does not match the baseline")
        model = build_dropout_model(baseline, config["dropout"], config["seed"])
        np.testing.assert_allclose(member_predictions(baseline, x[:4]), member_predictions(model, x[:4]),
                                   atol=1e-5, rtol=0)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]), loss="mse")
        return model

    def dataset(ix, model, shuffle=False):
        name = model.inputs[0].name.split(":")[0]
        data = tf.data.Dataset.from_tensor_slices(({name: x[ix]}, targets[ix]))
        if shuffle:
            data = data.shuffle(len(ix), seed=config["seed"], reshuffle_each_iteration=True)
        options = tf.data.Options()
        options.threading.private_threadpool_size = min(threads, 4)
        options.threading.max_intra_op_parallelism = 1
        return data.batch(config["batch_size"]).with_options(options).prefetch(1)

    class Diagnostics(tf.keras.callbacks.Callback):
        def __init__(self, val=None, phase="selection"):
            super().__init__()
            self.val, self.phase = val, phase

        def on_epoch_end(self, epoch, logs=None):
            if self.val is not None:
                pred = member_predictions(self.model, x[self.val]).mean(axis=1)
                logs["val_ensemble_mse"] = float(np.mean((pred.astype(float) - y[self.val, 0])**2))
            logs["learning_rate"] = float(self.model.optimizer.learning_rate.numpy())
            if not all(np.isfinite(v) for v in logs.values()):
                raise RuntimeError("Nonfinite training metric; model will not be activated")
            if epoch == 0 or (epoch + 1) % 25 == 0:
                print(json.dumps(dict(property=prop, phase=self.phase, epoch=epoch + 1, **logs)), flush=True)

    order = np.random.default_rng(config["seed"]).permutation(len(rows))
    n_val = max(1, int(np.ceil(len(rows) * config["validation_fraction"])))
    val, fit = order[:n_val], order[n_val:]
    rows["selection_split"] = "train"
    rows.loc[val, "selection_split"] = "validation"
    rows["final_fit"] = True
    rows.to_csv(output / "rows.csv", index=False)
    model = fresh_model()
    history = model.fit(dataset(fit, model, True), validation_data=dataset(val, model),
        epochs=config["max_epochs"], verbose=0, callbacks=[
            Diagnostics(val),
            tf.keras.callbacks.EarlyStopping(monitor="val_ensemble_mse", mode="min",
                patience=config["patience"], min_delta=config["min_delta"], restore_best_weights=False),
            tf.keras.callbacks.CSVLogger(str(output / "selection_history.csv")),
        ])
    selected = int(np.argmin(history.history["val_ensemble_mse"])) + 1
    del model
    # All rows, including the internal validation subset, now participate in fitting.
    model = fresh_model()
    model.fit(dataset(np.arange(len(rows)), model, True), epochs=selected, verbose=0, callbacks=[
        Diagnostics(phase="full_refit"), tf.keras.callbacks.CSVLogger(str(output / "full_history.csv")),
    ])
    model_path = output / f"{prop}.h5"
    model.save(model_path, include_optimizer=False)
    original = member_predictions(model, x[:16])
    loaded = tf.keras.models.load_model(model_path, compile=False)
    np.testing.assert_allclose(member_predictions(loaded, x[:16]), original, atol=1e-5, rtol=0)
    info = dict(status="COMPLETED", property=prop, device="CPU", samples=len(rows),
                selection_train=len(fit), selection_validation=len(val), test=0,
                selected_epochs=selected, selection_epochs_completed=len(history.epoch),
                final_fit_samples=len(rows), all_layers_trainable=True, historical_replay=False,
                parameters=model.count_params(), final_optimizer_steps=int(model.optimizer.iterations.numpy()),
                tensorflow=tf.__version__, **config)
    (output / "training.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--property", choices=["Eg", "Tg"], required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    train(args.property, args.rows, args.baseline, args.output, json.loads(args.config.read_text()))
