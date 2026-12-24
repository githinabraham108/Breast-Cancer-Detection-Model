# Breast-Cancer-Detection-Model

End-to-end classification workflow on the scikit-learn Breast Cancer dataset (30 numeric features) comparing five models with confusion matrices, classification reports, and error breakdowns.

## Tech & Libraries

* **Programming Language:** Python
* **Platform / Environment:** Jupyter Notebook 
* **Libraries Used:**
  * `numpy` (`np`) — numeric operations and `log1p` skewness transformations
  * `pandas` (`pd`) — DataFrame loading, inspection, correlation checks, and summary tables
  * `matplotlib` (`plt`) — figure sizing, tree plotting, and axis labels
  * `seaborn` (`sns`) — correlation and confusion-matrix heatmaps, plus boxplots
  * `scikit-learn` (`sklearn`) — dataset loading (`load_breast_cancer`), train/test splitting, `StandardScaler`, and classification models (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`, `SVC`) with evaluation metrics.
    
## Data Preprocessing Steps

1. **Dataset loading**: Loaded the Breast Cancer dataset as a DataFrame and previewed the head.
2. **Data cleaning**: Checked for missing values and duplicate rows, finding no imputation or deduplication required.
3. **Data partitioning**: Separated features (`x`) and target (`y`), then applied an 80/20 train-test split.
4. **Skewness check**: Sorted `x_train` by skewness and inspected min/max bounds across columns with skew > 2 (`area error`, `concavity error`, `fractal dimension error`, `perimeter error`, `radius error`, and `smoothness error`).
5. **Skewness transformation**: Applied `log1p` transformation to those 6 right-skewed error columns on `x_train` and mirrored the same transform on `x_test`.
6. **Handling outliers**: Reviewed boxplots and dropped outlier rows from both `x_train` and `y_train`, reducing the training set to `(411, 30)` after skewness correction to retain rows from the raw dataset.
7. **Feature encoding**: Confirmed via `x_train.info()` that all 30 features are numeric, so encoding was skipped.
8. **Multicollinearity check**: Computed `x_train.corr()`, filtered `|r| > 0.9`, visualized the heatmap, and retained all 30 features because correlations belong to measurement families rather than random noise.
9. **Feature scaling**: Applied `StandardScaler` on both `x_train` and `x_test` so all columns share a uniform scale.
10. **Class balance inspection**: Checked target distribution and noted mild class imbalance favoring category `1`.

## Modeling Summary

* **Logistic Regression:** Trained a default `LogisticRegression` classifier on the scaled features, evaluated predictions with a confusion matrix and classification report, plotted an annotation-only heatmap (`cbar=False`), and printed the accuracy and metrics.
* **Decision Tree Classifier:** Trained a depth-limited tree (`max_depth=5`), visualized the decision tree alongside a confusion-matrix heatmap without a colorbar, and logged accuracy plus classification metrics.
* **Random Forest:** Trained an ensemble of 100 trees (`n_estimators=100`, `max_depth=5`, `random_state=42`), generated its confusion-matrix heatmap without a colorbar, and printed the evaluation summary.
* **K-Nearest Neighbor (KNN):** Fit a default `KNeighborsClassifier` on the scaled data, plotted its confusion-matrix heatmap (`cbar=False`), and reported accuracy and classification scores.
* **Support Vector Classifier (SVM):** Trained a linear-kernel `SVC` (`C=1`, `gamma="scale"`), visualized its confusion-matrix heatmap without a colorbar, and printed the accuracy and classification report.


## Evaluation Summary

| Model | Accuracy | Precision (0, 1) | Recall (0, 1) | F1 Score (0, 1) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.98 | [0.98, 0.99] | [0.98, 0.96] | [0.98, 0.96] |
| SVM | 0.97 | [0.98, 0.97] | [0.95, 0.99] | [0.96, 0.98] |
| Random Forest | 0.96 | [0.98, 0.96] | [0.93, 0.96] | [0.95, 0.97] |
| KNN | 0.96 | [0.95, 0.96] | [0.93, 0.97] | [0.94, 0.97] |
| Decision Tree | 0.95 | [0.93, 0.96] | [0.93, 0.96] | [0.93, 0.96] |



| Model | True Positive | True Negative | False Positive | False Negative |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 70 | 42 | 1 | 1 |
| Decision Tree | 68 | 40 | 3 | 3 |
| Random Forest | 70 | 40 | 3 | 1 |
| KNN | 69 | 40 | 3 | 2 |
| SVM | 70 | 41 | 2 | 1 |

## Conclusion

Logistic Regression performs best overall with the highest accuracy (`0.98`) and fewest Type I/II errors, followed by SVM (`0.97`). Random Forest and KNN tie on accuracy (`0.96`), with Random Forest ahead on fewer combined errors in the confusion matrix, and Decision Tree ranks fifth (`0.95`).

`Logistic Regression -> SVM -> Random Forest -> KNN -> Decision Tree`
