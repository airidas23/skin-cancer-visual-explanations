# Individual work. Visual Explanations

This repository contains the implementation and generated results for an individual coursework project on skin lesion image classification and visual explainability.

## Project scope

The work uses a 5-class subset of the ISIC 2019 skin lesion dataset:

- `NV`
- `MEL`
- `BCC`
- `BKL`
- `AK`

The experimental subset contains 4000 RGB images in total, with 800 images per class. The data split is stratified into train, validation, and test sets with a `70/15/15` ratio.

## What was done

The project follows the assignment requirements:

1. Two image classification models with different complexity were trained.
2. Training and validation curves, performance metrics, and confusion matrices were generated.
3. Local explainability analysis was performed for each model using three methods:
   - `Grad-CAM`
   - `Integrated Gradients`
   - `LIME`
4. At least 10 instances per model were analyzed, including correctly classified examples from every class and misclassified cases.
5. Class model visualizations were generated for all 5 classes for both models.

## Repository contents

- [skin_cancer_xai_pipeline.py](skin_cancer_xai_pipeline.py): main project pipeline
- [skin_cancer_xai.ipynb](skin_cancer_xai.ipynb): executable notebook
- `artifacts/`: generated figures
- `data/`: result summaries in CSV and JSON format

## Key result files

- `artifacts/training_curves/`
- `artifacts/confusion_matrices/`
- `artifacts/local_explanations_model1/`
- `artifacts/local_explanations_model2/`
- `artifacts/class_visualizations_model1/`
- `artifacts/class_visualizations_model2/`
- `data/metrics_summary.csv`
- `data/model1_classification_report.csv`
- `data/model2_classification_report.csv`
- `data/model1_history.csv`
- `data/model2_history.csv`

## Notes

- This repository intentionally includes only the notebook, the pipeline, and generated results.
- The final written report submitted to Moodle is not included here.
- Model checkpoint files and raw dataset files are also excluded.
