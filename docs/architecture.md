# Architecture and CodeGraph

Run from the repository root. The installed plant-disease entry point dispatches into offline data, training, evaluation and prediction workflows. The Streamlit page imports only inference modules. PyTorch workers load RGB files from relative paths in the manifests.

```mermaid
flowchart LR
 CLI --> Data
 Data --> Manifests
 CLI --> Trainer
 Manifests --> Trainer
 Trainer --> Factory
 Trainer --> Checkpoints
 Checkpoints --> Evaluation
 Evaluation --> Bundle
 Bundle --> Loader
 Loader --> Factory
 App --> PredictionService
 CLI --> PredictionService
 PredictionService --> Validation
 PredictionService --> Transforms
 PredictionService --> GradCAM
 PredictionService --> Guidance
 Trainer --> Transforms
```

## Execution boundaries

- Training constructs a model through build_model, stages trainable blocks, monitors validation macro F1 and saves best and last checkpoints separately.
- compare_models considers complete runs on the same manifest. evaluate_model sets the uncertainty cutoff from validation scores and evaluates the fixed winner. export_model verifies the candidate before promotion.
- The production entry point is app/streamlit_app.py. app/preview.py is a local development entry point. Both use PredictionService.analyze_leaf. The standalone CLI and latency benchmark use that same interface.
- Each request verifies image content, corrects orientation, converts to RGB, calculates three scores and optionally captures gradients. A lock protects shared model hooks. Reset replaces the uploader widget and clears session results.
- The application has no database, migrations, user accounts or query layer. Training writes CSV, JSON and PyTorch artifacts. Serving reads local resources. The only SQLite database involved in code navigation belongs to CodeGraph.

## Dependency inspection

Start with codegraph explore "main train_model analyze_leaf" or the MCP equivalent. Then run codegraph callers analyze_leaf, codegraph impact build_transforms, codegraph affected src/plant_disease/services/prediction_service.py and codegraph cycles. CodeGraph identified the app, CLI, benchmark and evaluation paths to the prediction service. Exercise dynamic model dispatch and Streamlit reruns with pytest.
