# Hotel Price and Cancellation Prediction, Clustering

Group project (four members) on 119,390 bookings from a city hotel and a resort hotel in Portugal, July 2015 to August 2017 ([Kaggle: Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)). The notebook answers three questions:

| Task | Question | Methods | Result (test split) |
|---|---|---|---|
| Clustering | What kinds of customers stay at the hotels? | K-means, Gaussian mixture model | 6 booking types (K-means) and 8 (GMM); long-planned holidays are the largest group |
| Nightly rate | How much will a customer pay per night? | Ridge regression, random forest, ridge + random forest on the ridge residuals ("RidgeForest"), neural network | RidgeForest chosen: R² 0.801, RMSE about 26 euros |
| Cancellation | Will the booking be cancelled? | Logistic regression, random forest, multi-layer perceptron | Random forest chosen: ROC-AUC 0.837 (lead time alone: 0.618) |

## Validation

- The supervised tasks split the data by date, so the models are always tested on later bookings than they were trained on.
- Models are chosen by walk-forward (time-series) cross-validation, not by the test score.
- Scaling is fitted inside each cross-validation fold, so the validation folds never affect the training inputs.

## Running the notebook

1. Download `hotel_bookings.csv` from the Kaggle link above and save it as `data/hotel_bookings.csv`.
2. The fitted models are not included, so set `TRAIN_MODEL = True` at the start of each task to refit them. A full refit takes several hours.

The notebook is saved with all its outputs, so the results can be read without running it.

Python 3.14 with numpy, pandas, matplotlib, seaborn, scikit-learn, scipy, joblib and TensorFlow (versions listed at the top of the notebook).
