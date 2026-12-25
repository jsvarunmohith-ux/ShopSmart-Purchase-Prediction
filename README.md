# ShopSmart: E-Commerce Purchase Prediction

An end-to-end machine learning project that predicts whether an online shopping session will result in a purchase using customer browsing behaviour and engagement metrics.

## Project Overview

E-commerce businesses need to identify customers with high purchase intent to improve marketing efficiency and conversion rates.

This project investigates customer browsing patterns and develops classification models to predict purchase behaviour, with a particular focus on class imbalance, model optimization and data integrity.

## Dataset

The project uses the Online Shoppers Purchasing Intention dataset.

- Total observations: 12,330
- Original features: 17
- Engineered features: 3
- Target variable: Revenue
- Purchasing sessions: 15.47%
- Non-purchasing sessions: 84.53%

Dataset source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook

## Project Workflow

1. Problem definition and data understanding
2. Data cleaning and validation
3. Exploratory data analysis
4. Feature engineering
5. Data preprocessing
6. Stratified group-based train-test splitting
7. Machine learning model development
8. Hyperparameter optimization
9. Classification threshold optimization
10. Feature ablation and potential leakage assessment
11. Data integrity verification
12. Final model evaluation

## Exploratory Data Analysis

Key observations:

- The dataset exhibits significant class imbalance.
- New visitors demonstrated higher purchase conversion rates than returning visitors.
- Purchasing customers generally viewed more product-related pages and spent more time browsing.
- November recorded the highest purchase conversion rate among the observed months.
- PageValues exhibited the strongest numerical correlation with purchase behaviour.

## Feature Engineering

Three additional features were developed to represent customer engagement:

| Feature | Description |
|---|---|
| TotalPages | Total number of pages visited |
| TotalDuration | Total browsing duration |
| AverageTimePerPage | Average browsing time per page |

Feature ablation was conducted to investigate their contribution to predictive performance.

## Machine Learning Models

The following classification algorithms were explored:

- Decision Tree Classifier
- Random Forest Classifier
- XGBoost Classifier

Optimization techniques included:

- Class weighting
- Decision Tree pre-pruning
- Cost complexity post-pruning
- GridSearchCV
- Five-fold stratified group cross-validation
- Classification threshold optimization

## Evaluation Metric

F1 score was selected as the primary evaluation metric because of the imbalanced target distribution.

The assignment performance benchmark was an F1 score of 0.55.

## Final Model

Random Forest was selected as the final benchmark model.

| Hyperparameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | None |
| max_features | 0.5 |
| min_samples_leaf | 5 |
| class_weight | balanced |
| random_state | 42 |

## Results

Two feature configurations were evaluated to investigate potential target leakage associated with PageValues.

| Metric | With PageValues | Without PageValues |
|---|---:|---:|
| OOF F1 | 0.6775 | 0.4221 |
| Test F1 | 0.6952 | 0.4165 |
| Accuracy | 89.24% | 74.65% |
| Precision | 62.84% | 32.70% |
| Recall | 77.78% | 57.36% |
| Classification threshold | 0.475 | 0.35 |

The benchmark model exceeded the required F1 score by approximately 26.39%.

## Data Integrity and Leakage Assessment

An inconsistency in the initial train-test datasets was identified during evaluation. The datasets were reconstructed using the original split positions, and zero index overlap and zero group overlap were verified.

PageValues was separately investigated because its availability before purchase prediction could not be established.

Removing this feature reduced test F1 by approximately 40.08%, demonstrating substantial model dependence on PageValues.

## Business Applications

Subject to further validation, purchase intention prediction could support:

- Customer segmentation
- Targeted marketing campaigns
- Personalized product recommendations
- Prioritization of high-intent visitors
- Conversion rate optimization

## Limitations

- Prediction-time availability of PageValues remains unverified.
- The model excluding PageValues did not meet the assignment benchmark.
- Previous test exposure limits the independence of the corrected evaluation.
- The conservative model was not independently hyperparameter-tuned.
- Earlier exploratory model comparisons require revalidation using the corrected split.

## Future Improvements

- Verify the calculation and availability of PageValues.
- Develop additional features available before purchase.
- Independently optimize the conservative model.
- Validate performance using unseen external data.
- Develop an interactive prediction interface.

## Conclusion

This project demonstrates an end-to-end machine learning workflow, including exploratory data analysis, feature engineering, ensemble learning, hyperparameter optimization and responsible model evaluation.

The Random Forest benchmark achieved a corrected test F1 score of 0.6952, while highlighting the importance of data integrity and potential target leakage assessment.
