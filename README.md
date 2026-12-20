# Lab-4.1-Credit-Scoring-and-Expected-Loss
Evaluated ML models on imbalanced fraud data. Random Forest led with 99.96% accuracy and 0.9998 AUC, driving Expected Loss (EL = PD × LGD × EAD).

Credit Scoring, Fraud Detection, and Expected Loss Estimation

Objective & Dataset Profile

This lab builds and compares three supervised machine learning classifiers on the creditcard.csv dataset to predict fraudulent/default transactions (Class = 1) and quantify monetary risk using Expected Loss (EL).

  Dataset Size: 75,671 rows and 31 columns (Time, PCA features V1–V28, Amount, and target Class), with zero missing values across all columns.
  Class Imbalance: The dataset is heavily imbalanced, with 99.76% legitimate transactions (Class = 0) and only 0.24% fraud cases (Class = 1).
  Preprocessing & Split: Numerical features (excluding Time and Class) are standardized with StandardScaler. The data is split 80/20 using stratified sampling into 60,536 training rows and 15,135 test rows.

Model Comparison & Evaluation

All three models were trained with class_weight='balanced' to penalize missing the minority fraud class:

Model	Accuracy	Precision	Recall	F1-Score	ROC AUC
Logistic Regression	0.9767	0.0949	1.0000	0.1733	0.9991
Random Forest	0.9996	0.9697	0.8649	0.9143	0.9998
Decision Tree	0.9988	0.7436	0.7838	0.7632	0.8916

   Logistic Regression: Caught every single fraud case in the test set (100% recall), but generated a large number of false positives, yielding very low precision (9.49%).
   Random Forest: Delivered the most balanced and practical performance, achieving the highest accuracy (99.96%), precision (96.97%), F1-score (91.43%), and ROC AUC (0.9998).
   Decision Tree: Performed solidly overall (99.88% accuracy), but trailed Random Forest across precision, recall, F1-score, and ROC AUC.

Expected Loss (EL) Calculation
Using the formula $EL = PD \times LGD \times EAD$, where:

   PD (Probability of Default): Predicted fraud probability from the Random Forest model
   LGD (Loss Given Default): Assumed fixed at 40% (0.40)
   EAD (Exposure at Default): Unscaled original transaction Amount

The top 5 highest expected loss transactions identified in the test set are:

Row Index	Original Amount (EAD)	PD	LGD	Expected Loss (EL)
59637	$911.09	0.19	0.40	$69.24
1632	$7,712.43	0.02	0.40	$61.70
46998	$204.27	0.69	0.40	$56.38
42769	$118.30	0.98	0.40	$46.37
31002	$111.70	0.99	0.40	$44.23

Key Takeaway: Translating ML probabilities into dollar-denominated expected loss allows risk teams to prioritize high-value, high-risk transactions even when a large transaction like row 1632 ($7,712.43) has only a 2% predicted fraud probability.
