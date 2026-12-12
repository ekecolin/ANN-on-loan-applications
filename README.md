# Loan Approval Prediction with a Neural Network

A TensorFlow neural network that predicts whether a loan application will be approved, trained on 45,000 applications.

## Results

On 9,000 applications the model had never seen:

| Metric | Score |
|---|---|
| **Accuracy** | **91.8%** |
| Macro F1 | 0.88 |
| Approvals correctly identified (recall) | 76% |
| Precision on approvals | 85% |

For comparison, always predicting "rejected" would score 78%, so the model adds real predictive value.

## How it works

1. **Data:** 13 features per applicant, including age, income, employment experience, education, home ownership, loan amount, loan purpose, interest rate, credit score and previous defaults.
2. **Preparation:** label-encodes the yes/no features, one-hot encodes education, home ownership and loan purpose, and standardises all inputs.
3. **Model:** a feed-forward network with two hidden layers (ReLU) and a sigmoid output, trained with Adam and binary cross-entropy for 100 epochs on an 80/20 train/test split.
4. **Evaluation:** accuracy, confusion matrix and a full classification report, plus a worked prediction for a single new applicant.

## Files

- [`ANN_on_loan_applications.ipynb`](ANN_on_loan_applications.ipynb): the full notebook, with outputs
- [`loan_data.csv`](loan_data.csv): the dataset

## Tools

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · seaborn · Google Colab


## Author

Built by **Colin Ekedigwe**: [LinkedIn](https://linkedin.com/in/colin-ekedigwe) · [GitHub](https://github.com/ekecolin)
