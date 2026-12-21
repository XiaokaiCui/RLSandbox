# RLSandbox

RLSandbox is a hand-crafted deep learning and reinforcement learning framework designed to help people focus on the most creative parts of their work without worrying about data recording, monitoring, or the underlying training and evaluation infrastructure.

While I have used AI as a reference and debugging assistant, the code, architecture, and design decisions are my own, with a strong emphasis on usability, flexibility, and efficiency.

The 0.1.x releases will not yet include reinforcement learning functionality. The documentation, unit tests, and README are still under development. In the meantime, the following AI-generated content serves as a quick-start guide to the library.

RLSandbox is a PyTorch training harness. You describe a run once in a frozen configuration object, hand it a `DataLoader`, and it assembles the model, the optimiser, the loss and its weighting bookkeeping, a feature-extraction pipeline, a TensorBoard monitor, and checkpoint handling around a plain training loop. It targets the workflow where the interesting part of a problem is the data pipeline and the loss definition rather than the model architecture: the loop itself stays fixed and every stage of it is swappable.

The pieces it wires together:

- a frozen, validated configuration made of small spec dataclasses that can also be built from a plain dictionary;
- a feature-extractor stack that runs before the model and may itself hold learnable parameters;
- a loss wrapper that separates *what* the loss is from *how* per-batch losses are reduced and weighted into an epoch average;
- a TensorBoard monitor covering loss, learning rate, per-parameter gradients, parameter updates, and the outputs of each feature-extractor layer;
- best-checkpoint saving, early stopping, and resuming from a checkpoint.

## Install

```bash
pip install rlsandbox
```

Requirements: Python 3.11 or newer, `torch>=2.2,<3.0`, `tensorboard>=2.14,<3.0`, `pydantic>=2.6,<3.0`. Installing from a checkout:

```bash
git clone https://github.com/XiaokaiCui/RLSandbox.git
cd RLSandbox
pip install .
```

Subpackages are imported by full path, for example `from rlsandbox.core.deeplearning_platform import DeepLearningPlatform`. The top-level `rlsandbox` package holds metadata only and re-exports nothing.

## Quickstart

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from rlsandbox.core.configs import LossSpec, ModelSpec, OptimiserSpec, PlatformConfig
from rlsandbox.core.constants import LossTypes
from rlsandbox.core.deeplearning_platform import DeepLearningPlatform
from rlsandbox.networks import LSTMModelConfig

torch.manual_seed(0)
sequences = TensorDataset(torch.randn(256, 12, 4), torch.randn(256, 1))
train_loader = DataLoader(sequences, batch_size=32, shuffle=True)

config = PlatformConfig(
    device="cpu",
    network=ModelSpec(model_config=LSTMModelConfig(input_size=4, hidden_size=64, output_size=1)),
    optimiser=OptimiserSpec(optimiser_config={"lr": 1e-3}),
    loss=LossSpec(loss_type=LossTypes.MSE),
)

with DeepLearningPlatform(config, train_loader) as dlp:
    dlp.train(epochs=5)
```

Output looks like this:

```
11:45:46.684 INFO    The best model path: /tmp/rl_sandbox_model_hsy0r6zf/best_model.pt
11:45:47.176 INFO    Start TensorBoard with: tensorboard --logdir /tmp/.../rl_sandbox_monitor
11:45:47.176 INFO    The monitor path: /tmp/.../rl_sandbox_monitor/run_20261221_114546_674167
11:45:47.215 INFO    Epoch 00 | train_loss=0.8642
11:45:47.217 INFO    The best model (loss: 0.8641563653945923) has been saved to /tmp/.../best_model.pt
11:45:47.223 INFO    Epoch 01 | train_loss=0.8927
```

Nothing here was hand-written except the config. The `LSTMModel` was constructed from `ModelSpec`, the optimiser from `OptimiserSpec`, `nn.MSELoss` from `LossTypes.MSE`, a `DeviceTransFE` feature extractor was inserted to move batches onto the training device, and TensorBoard event files were written next to the checkpoint.

The examples further down reuse these imports and this `train_loader`, so they read as a continuation of the same script.

## One run, step by step

`DeepLearningPlatform(config, train_loader, *, model, optimiser, eval_loader, loss_fn, feature_extractor)` assembles the run. Every keyword except `train_loader` falls back to something built from `config`, so you either describe a component in the config or hand the constructed object in.

| Argument | If omitted |
| --- | --- |
| `config` | required, a `PlatformConfig` |
| `train_loader` | required, a `DataLoader` yielding `(x_batch, y_batch)` |
| `model` | built from `config.network` via the model registry |
| `optimiser` | built from `config.optimiser`, over the model's trainable parameters |
| `eval_loader` | no evaluation, no early stopping on a validation metric |
| `loss_fn` | built from `config.loss.loss_type` via the loss registry |
| `feature_extractor` | a `FeatureExtractorStack` built from `config.feature_extractor` |

| Method | Behaviour |
| --- | --- |
| `train(epochs, patience=None, eval_metric=None, feature_kwargs=None, monitor_kwargs=None)` | runs `epochs` epochs, evaluates on the cadence set by `eval_per_epoch`, saves the best checkpoint, stops early after `patience` |
| `train_one_epoch(...)` | one epoch, returns the weighted epoch loss |
| `evaluate(eval_metric, ...)` | one pass over `eval_loader` under `torch.inference_mode()`, returns `eval_metric` if a callback produced it, otherwise the average loss |
| `save_best_model(epoch, loss)` | saves only when `loss` beats the stored best |
| `load(path=None)` | restores model, feature extractor, optimiser state, global step, best epoch and best loss |
| `close()` | closes the TensorBoard writer and removes a platform directory the platform created itself |

`DeepLearningPlatform` is also a context manager: `close()` runs on exit, including when the body raises.

## Configuring the run

`PlatformConfig` is a frozen dataclass. Scalar fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `device` | `"cuda"` when available, else `"cpu"` | training device; asking for `"cuda"` without a GPU raises `RuntimeError` |
| `platform_directory` | a new temp directory | holds the checkpoint and the TensorBoard runs; see the directories section |
| `network` | `ModelSpec()` | which model to build when you do not pass one |
| `optimiser` | `OptimiserSpec()` | which optimiser to build when you do not pass one |
| `loss` | `LossSpec()` | loss type, its kwargs, reduction and weighting |
| `monitor_config` | `MonitorConfig()` | TensorBoard contents, frequencies and metric callbacks; `None` disables monitoring |
| `feature_extractor` | `FeatureExtractorSpecs()` | the pre-model pipeline |
| `batch_checks` | `False` | validate every batch's loss and weights (costs a device sync per batch) |
| `batch_print_freq` | `100` | log the running epoch loss every N batches; `None` silences it |
| `clip_norm` | `None` | gradient clipping; also logs the pre-clip total norm |
| `best_model_file` | `"best_model.pt"` | checkpoint filename inside `platform_directory`; `None` disables saving |
| `big_eval_dataset` | `False` | collect evaluation predictions on CPU instead of the GPU |
| `eval_per_epoch` | `1` | evaluate once every N epochs |
| `reuse_directory` | `False` | allow a non-empty `platform_directory`, and resume from its checkpoint |

The nested specs (`network`, `optimiser`, `loss`, `feature_extractor`, `monitor_config`) may be given as plain dictionaries. A dictionary is converted into its spec dataclass when the config is constructed, and validated:

```python
config = PlatformConfig(
    device="cpu",
    network={"model_type": "lstm", "model_config": {"input_size": 4, "hidden_size": 32, "output_size": 1}},
    optimiser={"optimiser_config": {"lr": 5e-3}},
    loss={"loss_type": "mae"},
    monitor_config={"plots": ["Loss/train", "LR/train"]},
)
```

The innermost leaf configs (`model_config`, `optimiser_config`, `loss_config`, `feature_extractor_config`) keep whatever form you wrote them in, so a leaf you wrote as a dictionary stays a dictionary and should be read as `config.network.model_config["input_size"]`.

`rlsandbox.utils.dataclass_loader` round-trips a config so a run can be stored as JSON:

```python
from rlsandbox.utils.dataclass_loader import default_config_dict, platform_config_from_dict

template = default_config_dict()                      # every field, JSON-serialisable
config = platform_config_from_dict({
    "device": "cpu",
    "clip_norm": 1.0,
    "loss": {"loss_type": "huber"},
})
```

Passing `platform_directory` is worth doing explicitly: the default temp directory comes with a warning that its contents are deleted on `close()` or interpreter exit.

## Models

One model is built in, `ModelTypes.LSTM`, a multi-layer LSTM with a small prediction head (`rlsandbox.networks.LSTMModel`). It expects a `(batch, sequence, features)` tensor and returns `(batch, output_size)`.

| `LSTMModelConfig` field | Default | Note |
| --- | --- | --- |
| `input_size` | `None` | inferred from the dataset when omitted, with a warning |
| `hidden_size`, `pre_output`, `output_size` | 64, 32, 1 | widths of the recurrent state and the head |
| `num_layers` | 2 | `dropout` only applies between LSTM layers |
| `dropout` | 0.15 | between layers, and before the final linear layer |
| `add_layer_norm` | `True` | `LayerNorm` over the recurrent state before the head |
| `add_cell_state` | `True` | feeds `h_n[-1]` and `c_n[-1]` into the head instead of only the last output step |
| `add_latest_features` | `True` | concatenates the last input step onto that state |

`input_size` is read from `dataset.input_size` or, for a `TensorDataset`, from the last dimension of the first tensor. Set it explicitly to skip the inference warning.

For anything else, pass the module yourself. `ModelSpec` and `OptimiserSpec` exist for quick experiments; a real project normally supplies the object:

```python
import torch.nn as nn
from rlsandbox.core.configs import LossSpec, OptimiserSpec, PlatformConfig
from rlsandbox.core.constants import LossTypes
from rlsandbox.core.deeplearning_platform import DeepLearningPlatform

flat_config = PlatformConfig(
    device="cpu",
    network=None,
    optimiser=OptimiserSpec(optimiser_config={"lr": 1e-3}),
    loss=LossSpec(loss_type=LossTypes.MSE),
    monitor_config=None,
)
model = nn.Sequential(nn.Flatten(1), nn.Linear(12 * 4, 1))

with DeepLearningPlatform(flat_config, train_loader, model=model) as dlp:
    dlp.train(epochs=2)
```

If your model takes several inputs, have the feature extractor return a dictionary as `x_batch` and set `ModelSpec(input_unpack=True)`, which calls `model(**x_batch)` instead of `model(x_batch)`:

```python
from rlsandbox.core.configs import ModelSpec

class TwoInputLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=16, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, sequence, mask):
        output, _ = self.lstm(sequence)
        return self.head(output[:, -1, :] * mask.unsqueeze(-1))

def add_mask(x_batch, y_batch, **kwargs):
    return {"x_batch": {"sequence": x_batch, "mask": torch.ones(x_batch.shape[0])}, "y_batch": y_batch}

unpacked_config = PlatformConfig(
    device="cpu",
    network=ModelSpec(input_unpack=True),
    optimiser=OptimiserSpec(optimiser_config={"lr": 1e-3}),
    loss=LossSpec(loss_type=LossTypes.MSE),
    feature_extractor={"feature_extractor_type": ["add_mask"], "feature_extractor_config": [None]},
    monitor_config=None,
)
with DeepLearningPlatform(unpacked_config, train_loader, model=TwoInputLSTM(input_size=4)) as dlp:
    dlp.train(epochs=2)
```

## Feature extractors

Everything that happens between the `DataLoader` and the model lives in a `FeatureExtractorStack`. Each extractor is called as `extractor(x_batch=..., y_batch=..., **kwargs)` and must return a dictionary containing at least `x_batch` and `y_batch`. Its return value is merged into the keyword arguments passed to the next extractor, so a later stage can see what an earlier stage produced. `DeviceTransFE` is always the first stage and cannot be removed: it recursively moves tensors nested in tensors, lists, tuples and dictionaries onto the platform device.

A plain function is the lightest way to add a stage. Name it in `FeatureExtractorSpecs` and give `None` as its config:

```python
from rlsandbox.core.configs import FeatureExtractorSpecs

def standardise(x_batch, y_batch, **kwargs):
    std = x_batch.std(dim=1, keepdim=True).clamp_min(1e-6)
    return {"x_batch": x_batch / std, "y_batch": y_batch}

fe_config = PlatformConfig(
    device="cpu",
    optimiser=OptimiserSpec(optimiser_config={"lr": 1e-3}),
    loss=LossSpec(loss_type=LossTypes.MSE),
    feature_extractor=FeatureExtractorSpecs(
        feature_extractor_type=["standardise"],
        feature_extractor_config=[None],
    ),
    monitor_config=None,
)
with DeepLearningPlatform(fe_config, train_loader) as dlp:
    print([type(e).__name__ for e in dlp.feature_extractor.extractors])   # ['DeviceTransFE', 'FunctionFE']
    dlp.train(epochs=2)
```

An extractor can be a `nn.Module` with its own learnable parameters, in which case the platform adds them to the optimiser as their own parameter group:

```python
class LearnedGainFE(nn.Module):
    def __init__(self, gain=1.0):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(float(gain)))

    def forward(self, x_batch, y_batch, **kwargs):
        return {"x_batch": x_batch * self.gain, "y_batch": y_batch}

learned_config = PlatformConfig(
    device="cpu",
    optimiser=OptimiserSpec(optimiser_config={"lr": 1e-3}),
    loss=LossSpec(loss_type=LossTypes.MSE),
    feature_extractor=FeatureExtractorSpecs(
        feature_extractor_type=["LearnedGainFE"],
        feature_extractor_config=[{"gain": 1.5}],
        init_lr=1e-1,          # learning rate for this extractor's own parameters
    ),
    monitor_config=None,
)
with DeepLearningPlatform(learned_config, train_loader) as dlp:
    dlp.train(epochs=2)
    print([g["lr"] for g in dlp.optimiser.param_groups])   # [0.001, 0.1]
```

`feature_extractor_config` entries are keyword arguments for the constructor, and `init_lr` sets the learning rate of the added parameter group, falling back to the first group's rate when unset. Because the extractor's parameters are optimised, they must end up on the platform device, which the platform's `.to()` call handles for you.

`feature_kwargs` are passed to every extractor at call time, which is how you feed per-epoch data such as a schedule or an environment handle:

```python
with DeepLearningPlatform(fe_config, train_loader) as dlp:
    dlp.train(epochs=3, feature_kwargs={"noise_scale": 0.05})
```

Build the stack yourself when you want full control, including passing already-constructed modules:

```python
from rlsandbox.feature_extractors.feature_stacker import FeatureExtractorStack

stack = FeatureExtractorStack([LearnedGainFE(1.5)], device="cpu", init_lr=1e-1)
with DeepLearningPlatform(fe_config, train_loader, feature_extractor=stack) as dlp:
    dlp.train(epochs=2)
```

## Losses, reductions and weights

`config.loss` answers two separate questions. `loss_type` and `loss_config` say what the loss is. `reduction_func` and `weight_func` say how a batch of unreduced losses becomes a scalar for `backward()`, and how batch scalars are combined into the reported epoch loss. These two are mutually exclusive: when `reduction_func` is set, `weight_func` is ignored, because a custom reduction already produces both the loss and its weight.

Built-in loss types map onto `torch.nn` modules: `mse`, `mae`, `huber`, `smooth_l1`, `cross_entropy`, `binary_cross_entropy`, `bce_with_logits`, `nll`, `kl_divergence`, `poisson_nll`, `hinge_embedding`. Constructor arguments go in `loss_config`:

```python
from rlsandbox.core.constants import LossTypes

LossSpec(loss_type=LossTypes.SMOOTH_L1, loss_config={"beta": 0.5})
```

Or skip the registry and pass the loss object directly, which is the simplest route for a custom loss:

```python
import torch.nn as nn

with DeepLearningPlatform(fe_config, train_loader, loss_fn=nn.HuberLoss(delta=1.0)) as dlp:
    dlp.train(epochs=2)
```

By default `weight_func=LossWeightTypes.BASIC_MEAN` is used, which requires the loss to reduce natively to a scalar (its `reduction` must be `"mean"`) and weights each batch by its element count. That is the right default for the usual `nn.MSELoss`-style setup, and it is what makes the printed `train_loss` a properly weighted average across batches of different sizes.

When per-sample weighting matters, set `reduction_func`. The loss is forced to unreduced output, and the reduction function returns the scalar loss plus the weight that the epoch aggregation uses:

| `LossReductionTypes` | Result |
| --- | --- |
| `SUM` | sum of all unreduced losses, weighted by batch size |
| `BATCH_MEAN` | sum divided by batch size, for losses such as KL divergence |
| `MEAN` | sum divided by the number of elements |
| `WEIGHTED_MEAN` | weighted mean, from `sample_weights` or `targets[..., weights_idx]` |

Per-batch keyword arguments for a reduction come from a `batch_loss_kwargs_func`, an extra extractor whose return dictionary is handed to the reduction. This is the clean way to carry sample weights that live in the raw batch:

```python
from rlsandbox.core.constants import LossReductionTypes

def split_weights(x_batch, y_batch, **kwargs):
    # targets arrive as [target, weight] pairs
    return {"x_batch": x_batch, "y_batch": y_batch[..., :1], "sample_weights": y_batch[..., 1:]}

def weight_kwargs(x_batch, y_batch, sample_weights, **kwargs):
    return {"sample_weights": sample_weights}

weighted_config = PlatformConfig(
    device="cpu",
    optimiser=OptimiserSpec(optimiser_config={"lr": 1e-3}),
    loss=LossSpec(loss_type=LossTypes.MSE, reduction_func=LossReductionTypes.WEIGHTED_MEAN),
    feature_extractor=FeatureExtractorSpecs(
        feature_extractor_type=["split_weights"],
        feature_extractor_config=[None],
        batch_loss_kwargs_func="weight_kwargs",
    ),
    monitor_config=None,
)

paired = TensorDataset(torch.randn(128, 12, 4), torch.cat([torch.randn(128, 1), torch.rand(128, 1)], dim=-1))
paired_loader = DataLoader(paired, batch_size=32, shuffle=True)

with DeepLearningPlatform(weighted_config, paired_loader) as dlp:
    dlp.train(epochs=3)
```

`split_weights` runs as a feature extractor, so `sample_weights` is already in the keyword arguments when `weight_kwargs` runs. A `weights_idx` in `wrapper_kwargs` is the shorter equivalent when weights are a column of the target tensor, but the predictions then no longer match the target tensor's shape and PyTorch warns about broadcasting; splitting in a feature extractor avoids that.

Custom reductions subclass `BaseReduction` and return `(batch_loss, unit_loss, total_weight, invalid_weight)`, where `batch_loss` is what `backward()` sees, `unit_loss` is a detached average loss per unit of weight used for reporting, `total_weight` is the batch's effective weight, and `invalid_weight` is a boolean scalar flagging a bad denominator. Custom weights subclass `BaseWeight` and return `(unit_loss, total_weight, invalid_weight)`. Neither may hold parameters or submodules.

```python
from rlsandbox.losses.loss_helpers import BaseWeight

class IgnoreZeroTargets(BaseWeight):
    def calculate(self, loss, predictions, targets, **kwargs):
        counted = int((targets != 0).sum())                  # targets that carry information
        weight = targets.new_tensor(counted, dtype=torch.long)
        invalid = targets.new_zeros((), dtype=torch.bool)
        return loss.detach(), weight, invalid

weight_only_config = PlatformConfig(
    device="cpu",
    optimiser=OptimiserSpec(optimiser_config={"lr": 1e-3}),
    loss=LossSpec(loss_type=LossTypes.MSE, weight_func="IgnoreZeroTargets"),
    monitor_config=None,
)
with DeepLearningPlatform(weight_only_config, train_loader) as dlp:
    dlp.train(epochs=2)
```

`batch_checks` is the debugging switch for all of this. With `batch_checks=True`, a batch whose weights sum to zero, whose weights are negative or non-finite, or whose loss is non-finite raises immediately. With the default `False`, the checks are deferred to the end of the epoch, which is cheaper: a non-finite loss or a zero reduction divisor still aborts the run with a `ValueError`, while a batch that contributed no weight at all is reported as a warning, because `optimiser.step()` still ran on it and momentum or weight decay may have moved your parameters.

## Monitoring

`MonitorConfig` decides what reaches TensorBoard. Plots are chosen from `TrainingPlot`, whose values are the tag names you will see:

| `TrainingPlot` | Tags written |
| --- | --- |
| `TRAINING_LOSS` | `Loss/train` |
| `LEARNING_RATE` | `LR/train/group_0`, one per parameter group |
| `EVAL_LOSS` | `Loss/evaluation` |
| `PARAMETER_NORM`, `PARAMETER_HISTOGRAM` | `Parameters/norm/model.lstm.weight_ih_l0`, `Parameters/distribution/...` |
| `GRADIENT_NORM`, `GRADIENT_HISTOGRAM` | `Gradients/norm/model.lstm.weight_ih_l0`, `Gradients/distribution/...` |
| `UPDATE_NORM`, `RELATIVE_UPDATE`, `UPDATE_HISTOGRAM` | `Updates/norm/...`, `Updates/relative/...`, `Updates/distribution/...` |

Parameter names are prefixed `model.` or `feature_extractor.`, and updates are computed by snapshotting parameters before `optimiser.step()`. When `clip_norm` is set, `Gradients/norm/total_pre_clip` also records the gradient norm before clipping, since the per-parameter tags are written after it.

```python
from rlsandbox.core.configs import MonitorConfig
from rlsandbox.core.constants import PlotTypes, TrainingPlot

def mean_absolute_error(all_targets, all_predictions):
    return (all_targets - all_predictions).abs().mean()

monitored_config = PlatformConfig(
    device="cpu",
    optimiser=OptimiserSpec(optimiser_config={"lr": 1e-3}),
    loss=LossSpec(loss_type=LossTypes.MSE),
    monitor_config=MonitorConfig(
        plots={TrainingPlot.TRAINING_LOSS, TrainingPlot.EVAL_LOSS, TrainingPlot.GRADIENT_NORM},
        eval_callbacks=[("mae", PlotTypes.ADD_SCALAR, "mean_absolute_error")],
        scalar_frequency=25,
        histogram_frequency=50,
    ),
)
eval_loader = DataLoader(TensorDataset(torch.randn(64, 12, 4), torch.randn(64, 1)), batch_size=32)

with DeepLearningPlatform(monitored_config, train_loader, eval_loader=eval_loader) as dlp:
    dlp.train(epochs=5, patience=3, eval_metric="mae")
    print(dlp.evaluate("mae"))
```

A callback is registered as `(metric_name, PlotTypes, function_name)` and is resolved by name from the script you are running, or registered directly on the monitor if you would rather not rely on name resolution:

```python
def root_mean_squared_error(all_targets, all_predictions):
    return (all_targets - all_predictions).pow(2).mean().sqrt()

def prediction_errors(all_targets, all_predictions):
    return all_targets - all_predictions

with DeepLearningPlatform(monitored_config, train_loader, eval_loader=eval_loader) as dlp:
    dlp.monitor.register_eval_metrics_functions(("rmse", PlotTypes.ADD_SCALAR), root_mean_squared_error)
    dlp.monitor.register_training_metrics_functions(("bias", PlotTypes.ADD_HISTOGRAM), prediction_errors)
    dlp.train(epochs=2, eval_metric="rmse")
```

Callbacks receive `(all_targets, all_predictions)` detached, and `monitor_kwargs` are forwarded to them. During training they see one batch; during evaluation they see every prediction and target from the eval pass concatenated together, so evaluation callbacks can compute dataset-level metrics. `PlotTypes.ADD_SCALAR` and `ADD_HISTOGRAM` log the return value as-is, while `PlotTypes.MIXED_PLOTS` expects a dictionary mapping `(sub_metric_name, PlotTypes)` to values, which lets one callback emit several tags at once:

```python
def prediction_summary(all_targets, all_predictions):
    return {
        ("mean", PlotTypes.ADD_SCALAR): all_predictions.mean(),
        ("errors", PlotTypes.ADD_HISTOGRAM): (all_targets - all_predictions),
    }
```

Evaluation tags get an `/eval` suffix, so `("mae", PlotTypes.ADD_SCALAR)` shows up as `mae/eval`. Logging cadence is driven by `scalar_frequency`, `histogram_frequency` and `mixed_frequency`: a metric of that kind is recorded when `step % frequency == 0`, which means step 0 is always recorded on its own. Parameter snapshots for the update plots use `histogram_frequency`. Feature-extraction layers are logged automatically under `features/train/<index>_<ClassName>/...` as mean, standard deviation and histograms, gated by the scalar and histogram frequencies; evaluation currently passes no monitor step, so `features/...` tags only appear for training.

Read the logs with the command the platform prints for you:

```bash
tensorboard --logdir <platform_directory>/rl_sandbox_monitor
```

## Checkpoints, resuming, and directories

`best_model_file` defaults to `best_model.pt` inside `platform_directory`, and it is written whenever the tracked loss improves. Tracked loss is the evaluation metric when an `eval_loader` is present (that is why a run can save a checkpoint while its `train_loss` gets worse), and the training loss otherwise. The file holds the model state, the feature extractor state, the optimiser state and class name, the global step, the best epoch and the best loss.

Resuming means reusing the same directory:

```python
from dataclasses import replace
from pathlib import Path

first_config = PlatformConfig(
    device="cpu",
    platform_directory=Path("./runs/season1"),
    network=ModelSpec(model_config={"input_size": 4, "hidden_size": 32}),
    optimiser=OptimiserSpec(optimiser_config={"lr": 1e-3}),
    loss=LossSpec(loss_type=LossTypes.MSE),
)
with DeepLearningPlatform(first_config, train_loader) as dlp:
    dlp.train(epochs=3)

resume_config = replace(first_config, reuse_directory=True)
with DeepLearningPlatform(resume_config, train_loader) as dlp:
    dlp.train(epochs=3)          # continues from best_epoch + 1, with the checkpoint's global step
```

With `reuse_directory=True` and a checkpoint present, the platform loads it during construction: model, feature extractor, global step, best epoch and best loss come back, and the optimiser is rebuilt from your config. Note that `load()` sets the current epoch to `best_epoch + 1` rather than to the last epoch the previous run reached, so any epochs trained after the best checkpoint are replayed. Call `dlp.load()` explicitly if you also want the optimiser's momenta. `load()` refuses when the checkpoint's optimiser class differs from the current one, and tells you which class to use.

`platform_directory` deserves attention. If you do not pass one, RLSandbox creates a temporary directory, warns you about it, and deletes it when `close()` runs or the interpreter exits, so copy the checkpoint out if you want to keep it. If you do pass one and it is not empty, construction raises `FileExistsError` unless you set `reuse_directory=True`, and a directory you provided is never deleted. A platform deletes a directory only if it created it, and at most once, so several platforms sharing one config are safe. `close()` is idempotent and closes the TensorBoard writer either way.

## Conventions worth knowing

**Names are resolved from the script you run.** Anywhere a config field accepts a string (`loss_type`, `weight_func`, `reduction_func`, `feature_extractor_type`, `batch_loss_kwargs_func`, and the metric callbacks), the name is looked up in the `__main__` namespace of the running script. A top-level function defined in that script resolves; a function imported from another module does not, and you get a message listing the valid enum values instead. Classes are more forgiving: a `nn.Module` subclass resolves as long as its name is in the running script's namespace, including one you imported with `from module import TheClass`. When a name would have to be imported, prefer passing the object directly (`loss_fn=`, `optimiser=`, `feature_extractor=`) or registering a callback on the monitor.

**Objects and configs are two routes to the same component, never both for the same component.** Passing `optimiser` without `model` raises, since an optimiser for a different model would silently train the wrong parameters. An optimiser containing parameters that belong to neither the model nor the feature extractor also raises.

**Shapes.** With `LossWeightTypes.BASIC_MEAN`, predictions and targets must have identical shapes. When you use a custom reduction and the unreduced loss has more values than both predictions and targets, the wrapper raises rather than silently letting PyTorch broadcast a `[B, 1]` prediction against a `[B, 2]` target.

**Early stopping.** `patience` counts epochs since the best tracked metric, and must be a multiple of `eval_per_epoch` when an `eval_loader` is present. The first epoch is always evaluated.

**Devices.** `device="cuda"` becomes the current CUDA device, and requesting it without a GPU raises. Before training starts the platform checks that model parameters, feature extractor parameters and optimiser parameters are all on that device and that the optimiser's parameters belong to them.

**Logging level.** The platform logger reads the `LOG_LEVEL` environment variable (`debug`, `info`, `warning`, `error`, `critical`), defaulting to `info`. Timestamps are UTC.

**Evaluation needs an eval loader.** `evaluate()` asserts that `eval_loader` was provided. Without evaluation callbacks it returns the average eval loss, even when you name an `eval_metric` that no callback produced.

## Repository layout

| Module | Contents |
| --- | --- |
| `rlsandbox.core.deeplearning_platform` | `DeepLearningPlatform`, the training and evaluation loops |
| `rlsandbox.core.configs` | `PlatformConfig` and the spec dataclasses |
| `rlsandbox.core.constants` | the enums: `LossTypes`, `LossReductionTypes`, `LossWeightTypes`, `ModelTypes`, `OptimiserTypes`, `FeatureExtractorTypes`, `TrainingPlot`, `PlotTypes` |
| `rlsandbox.core.monitor` | `TrainingMonitor`, TensorBoard logging |
| `rlsandbox.core.logger` | the console logger |
| `rlsandbox.feature_extractors` | `DeviceTransFE`, `FeatureExtractorStack`, the feature-extractor registry |
| `rlsandbox.losses` | `LossWrapper`, `BaseReduction`, `BaseWeight`, the loss registry |
| `rlsandbox.networks` | `LSTMModel` and its config, the model registry |
| `rlsandbox.optimisers` | the optimiser registry (`ADAM` today) and `AdamConfig` |
| `rlsandbox.utils.dataclass_loader` | `platform_config_from_dict`, `default_config_dict` |
| `rlsandbox.utils.utils` | config-to-object resolution, device handling, validation helpers |

## License

Apache-2.0. See `LICENSE`.
