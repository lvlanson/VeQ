# ADR-0011 The .veq file format

- Status: Accepted
- Date: 2026-11-29
- Deciders: Thomas Davies

## Context
Model configurations can be saved for reloading when pausing training, retraining or simply using the model. Therefore a format has to be set, which allows the desired functionality. Possible functionality is reloading the weights of the model, reloading the learning strategy, reloading the training strategy or other different values or parameters during training. Other than that it has to be decided if the weights will be pickled into a binary or if they will be saved raw.

## Decision
The `.veq` format will be a zip container. It will contain
- `config.json` describing the component names, hyperparameters and versioning of the components
- `weights.safetensors` the weights of the models as state_dict (including backbone either by reference with hash check or as weights)
- `metadata.json` format_version, VeQ version, backend, torch version, timestamp
- `training` (optional) strategy, optimizer state, epoch/step, RNG states which will load on the minor versions seamlessly
The API will be `veq.save(model, path)` to save the model, and by adding `trainer=trainer` the optional training parameters will be saved too. `veq.load` will purely load the model without training regime, while `veq.Trainer.resume(path)` will allow to continue training from the last state. Weights will not be pickled, hence no code can be executed when loading. Loading a config using a rust backend will load in the pytorch environment.

## Consequences
- (+) High degree of reproducibility
- (+) High degree of flexibility since a state_dictionary can be read by any language
- (+) Training can be continued at any point
- (-) Versioning can be tricky to deal with
- (-) migration between versions will be tedious
- (-) registry of component names is required

## Alternatives
- `torch.save`/pickle: loading can run arbitrary code
- dont allow saving train states: no possibility of resuming training
