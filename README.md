
# Injury Risk Prediction: ML Teaching Curriculum

A 4-week beginner-friendly machine learning curriculum built around a real sports analytics problem: predicting ACL injury risk in collegiate athletes.

Designed and taught for Biotech Mini Missions. Each week builds on the last, from raw data exploration all the way to training, evaluating, and interpreting machine learning models.

---

## What This Project Covers

**Week 1: Exploring the Data**
Loading and exploring a real athlete dataset, handling missing values, visualizing distributions, and finding the features most correlated with injury risk using a correlation heatmap.

**Week 2: Preparing the Data**
Encoding categorical variables with one-hot encoding, scaling numerical features with StandardScaler, separating features from the target variable, and finalizing a clean dataset ready for modeling.

**Week 3: Training and Evaluating Models**
Train/test splitting, training Logistic Regression and Decision Tree classifiers, generating predictions, and evaluating performance with accuracy, precision, recall, confusion matrix, and feature importance.

**Week 4: Final**
Comparing models side by side and building the final injury risk prediction system. The web app is in [athleteiq/athleteiq](athleteiq/athleteiq).

---


## Dataset

200 collegiate athletes across 17 features including training intensity, fatigue score, recovery days, ACL risk score, load balance score, and injury indicator.

Target variable: `Injury_Indicator`, whether the athlete sustained an ACL injury (1 = Yes, 0 = No).

https://www.kaggle.com/datasets/ziya07/athlete-injury-and-performance-dataset/data
---

## Models Used

- Logistic Regression: learns a sigmoid function mapping athlete features to injury probability
- Decision Tree Classifier: builds a sequence of yes/no splits using Gini impurity

Both models are evaluated on accuracy, precision, recall, and a confusion matrix with emphasis on recall for the injured class.

---

## Key Results

- Logistic Regression and Decision Tree both trained and evaluated on an 80/20 train/test split with stratification
- Feature importance analysis shows ACL Risk Score as the dominant predictor in both models
- Evaluation prioritizes recall on the injured class because missing a real injury is a more costly mistake than a false positive

---

## Skills Demonstrated

- Exploratory data analysis and visualization (pandas, seaborn, matplotlib)
- Feature engineering: encoding, scaling, feature selection
- Supervised classification with scikit-learn
- Model evaluation beyond accuracy: precision, recall, confusion matrix
- Curriculum design and beginner-friendly technical communication

---

## Context

Built as part of **Biotech Mini Missions**, a student-led project series introducing beginners to machine learning through real-world problems. This repository serves as the full teaching record: notebooks, slides, and scripts in one place.

---

## Author

**Sithranjan Suresh**, CS student at UT Dallas
