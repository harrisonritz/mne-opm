# Preprocessing modules

Each preprocessing step is an independent module under
`custom.preprocessing`. Every module exposes a `run(cfg)` function that
accepts a `SimpleNamespace` configuration object.

## Analysis modules

### bad_segments

```{eval-rst}
.. automodule:: custom.preprocessing.bad_segments
   :members:
   :no-index:
```

### bad_channels

```{eval-rst}
.. automodule:: custom.preprocessing.bad_channels
   :members:
   :no-index:
```

### manual_channel

```{eval-rst}
.. automodule:: custom.preprocessing.manual_channel
   :members:
   :no-index:
```

### apply_hfc

```{eval-rst}
.. automodule:: custom.preprocessing.apply_hfc
   :members:
   :no-index:
```

### zca_filter

```{eval-rst}
.. automodule:: custom.preprocessing.zca_filter
   :members:
   :no-index:
```

### bad_epochs

```{eval-rst}
.. automodule:: custom.preprocessing.bad_epochs
   :members:
   :no-index:
```

### bad_ICs

```{eval-rst}
.. automodule:: custom.preprocessing.bad_ICs
   :members:
   :no-index:
```

### ica_convergence

```{eval-rst}
.. automodule:: custom.preprocessing.ica_convergence
   :members:
   :no-index:
```

### manual_ica

```{eval-rst}
.. automodule:: custom.preprocessing.manual_ica
   :members:
   :no-index:
```

### coreg

```{eval-rst}
.. automodule:: custom.preprocessing.coreg
   :members:
   :no-index:
```

## In-memory API

`custom.preprocessing.inmemory` runs the same algorithms as the analysis
modules on MNE objects that are already in memory, for scripts that do not use
an mne-bids-pipeline config or BIDS derivatives. Each function takes explicit
keyword arguments (defaults: the TSX configuration) and calls the method of the
matching analysis class, so both routes share one implementation.

```python
from custom.preprocessing import inmemory

inmemory.annotate_breaks(raw)
raw, segments = inmemory.annotate_bad_segments(raw, stage="1")
bads, channel_table, _ = inmemory.find_bad_channels(raw)
raw.info["bads"] = sorted(set(raw.info["bads"]) | set(bads))
inmemory.apply_hfc(raw, order=3)
# ... filter, fit ICA ...
exclude, ic_table, _ = inmemory.find_bad_ics(ica, raw_filt)
ica.exclude = exclude
# ... apply ICA, epoch ...
epochs, dropped = inmemory.drop_bad_epochs(epochs)
```

```{eval-rst}
.. automodule:: custom.preprocessing.inmemory
   :members:
   :no-index:
```
