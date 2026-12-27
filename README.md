<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo/veq-logo-dark.svg">
    <img alt="VeQ" src="docs/_static/logo/veq-logo-light.svg" width="360">
  </picture>
</p>

<p align="center">
  Vector quantization for PyTorch
</p>

---

# VeQ

Vector quantization for PyTorch: LVQ, GLVQ, GMLVQ and related
prototype-based methods.

**Status:** early development, not yet released.

**Documentation:** https://lvlanson.github.io/VeQ/

## Three ways to train

You can train the same model in three ways. All three run the same training. They
only differ in how much of it you write yourself.

> **Note:** VeQ is in early development. The training part shown here is planned
> and not available yet.

### Setup

The setup is the same for all three.

<details>
<summary>Imports and example data</summary>

```python
from functools import partial

import torch
from torch.utils.data import DataLoader, TensorDataset

import veq
from veq import SupervisedGradientStrategy, VQModel, start_run
from veq.distances.euclidean import SquaredEuclideanDistance
from veq.history import TrainingRun
from veq.losses import GLVQLoss
from veq.prototypes.labeled_prototypes import LabeledPrototypes
from veq.readouts import WinnerLabel

# two clouds of points, one per class
points = torch.cat([torch.randn(100, 2) - 2, torch.randn(100, 2) + 2])
labels = torch.cat([torch.zeros(100), torch.ones(100)]).long()
data = TensorDataset(points, labels)
```

</details>

```python
# what the model is: one prototype per class, in 2 dimensions
model = VQModel(
    LabeledPrototypes({0: 1, 1: 1}, dim=2),
    SquaredEuclideanDistance(),
    WinnerLabel(),
)

# how the model learns
strategy = SupervisedGradientStrategy(GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1)

# your data, split into batches
loader = DataLoader(data, batch_size=32, shuffle=True)
```

### Training

Pick one of the three. The `Trainer` is a good default.

<table>
<tr>
<th align="left">What you write</th>
<th align="left">Who does what</th>
</tr>
<tr>
<td valign="top">

**1. Write the loop yourself**<br>
Full control over every step.

```python
torch.manual_seed(0)
details = TrainingRun(strategy.config(), epochs=50, seed=0)
run = start_run(model, strategy, details)
for epoch in range(50):
    for x, y in loader:
        strategy.step(run, x, y)
```

</td>
<td valign="top" nowrap>

<b>You:</b><br>
start the run<br>
loop over epochs<br>
loop over batches<br>
decide when to stop

<b>VeQ:</b><br>
updates the prototypes

</td>
</tr>
<tr>
<td valign="top">

**2. Use the <code>Trainer</code>**<br>
It runs the loop from 1 for you. You only say how many epochs.

```python
trainer = veq.Trainer(strategy)
trainer.fit(model, loader, epochs=50, seed=0)
```

</td>
<td valign="top" nowrap>

<b>You:</b><br>
set the number of epochs

<b>VeQ:</b><br>
everything else

</td>
</tr>
<tr>
<td valign="top">

**3. Use <code>veq.fit</code>**<br>
It uses the <code>Trainer</code> from 2 and stops when the model no longer improves.

```python
veq.fit(model, strategy, loader)
```

</td>
<td valign="top" nowrap>

<b>VeQ:</b><br>
everything

</td>
</tr>
</table>

A run is one training of one model from start to end. An epoch is one pass over
the whole training data, and a batch is a small group of data points that is
processed together.

### Prediction

```python
predicted_labels = model.predict(points)
```

You can switch between the three ways without changing your model or your
strategy, because each way uses the one before it.

## License
See LICENSE.
