"""multimodal-psych-ai — explainable multimodal psychiatric assessment framework.

Subpackages
-----------
data              dataset loaders, splits, virtual-participant construction
preprocessing     per-modality transforms, augmentation and caching
models            numeric / speech / facial branches and the fusion network
training          trainers, loss functions, schedulers, calibration
evaluation        metrics, ablation runner, bootstrap confidence intervals
explainability    SHAP, Grad-CAM++, audio saliency, modality attribution
export            ONNX export and the website artifact writer
"""

__version__ = "1.0.0"
