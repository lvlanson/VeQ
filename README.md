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

VeQ separates *what* a model is from *how* it is trained. You choose how much
control you want:

```mermaid
flowchart TB
  subgraph L3["veq.fit(model, strategy, data) - level 3: runs until converged"]
    direction TB
    conv{"converged?<br/>(stopping criterion)"}
    subgraph L2["veq.Trainer(strategy).train(model, data, epochs) - level 2: epochs + callbacks"]
      direction TB
      subgraph L1["Granular - level 1: your own loop"]
        direction TB
        sr["start_run(model, strategy, details)<br/>copy inference rule + TRAINING_RUN event"]
        loop["for each batch:<br/>strategy.step(model, x, y)"]
        sr --> loop
      end
      cb["callbacks, logging, epoch counting"]
      L1 --> cb
    end
    L2 --> conv
    conv -- no --> L2
  end
  conv -- yes --> pred["model.predict(x)<br/>uses inference rule"]

```

```python
# 1. Granular: full control, your own loop
start_run(model, strategy)
for x, y in loader:
    strategy.step(model, x, y)

# 2. Trainer: epochs and callbacks handled for you
veq.Trainer(strategy).train(model, loader, epochs=50)

# 3. fit: trains until converged
veq.fit(model, strategy, loader)

model.predict(x_test)
```

Each level wraps the one below it, so you can always drop down a level
without rewriting your model. See [ADR-0019](docs/adr/0019-stateless-strategy.md).

## License
See LICENSE.
