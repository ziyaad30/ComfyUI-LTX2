# TODO

## Move the Gemma Cache app into a separate repository

Move the current app into a new, standalone repository with the following structure:

```text
new-repo/
├── gemma_cache_app.py
├── requirements.txt
└── studio/
    ├── management/
    │   └── settings.py
    ├── gemma_cache_engine_v23.py
    ├── gemma_cache_i2v_engine_v23.py
    ├── gemma_cache_sampler_v23.py
    ├── gemma_cache_quant_linear.py
    └── gemma_cache_kquant_kernels.py
```
