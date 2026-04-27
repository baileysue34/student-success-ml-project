# Predicting Student Success in Mathematics Using Machine Learning

## 📌 Overview
This project applies machine learning to predict whether students will pass or fail a mathematics course. The goal is to identify at-risk students early so educators can intervene and improve outcomes.

---

## 🎯 Business Problem
Mathematics is cumulative—students who fall behind early often struggle to recover. Schools need a way to identify at-risk students *before* final grades are determined so they can provide support.

---

## 📊 Data
- Source: UCI Student Performance Dataset  
- Target Variable:
  - Pass = Final grade (G3) ≥ 10  
  - Fail = Final grade (G3) < 10  

### Key Features:
- Study time  
- Number of past failures  
- Absences  
- Parental education (Medu, Fedu)  
- Internet access  
- Prior grades (G1, G2)

---

## 🤖 Methods
Two machine learning models were used:

- **Logistic Regression**
  - Chosen for interpretability and binary classification
- **Decision Tree**
  - Chosen for capturing nonlinear relationships and rule-based insights

### Model Strategy:
1. **Full Model** (includes prior grades G1, G2)  
2. **Early-Warning Model** (excludes prior grades)

---

## 📈 Results

| Model | Accuracy | ROC-AUC |
|------|--------|--------|
| Logistic Regression (G1,G2) | 0.88 | 0.91 |
| Decision Tree (G1,G2) | 0.85 | 0.87 |
| Logistic Regression (Early) | 0.73 | 0.76 |
| Decision Tree (Early) | 0.70 | 0.73 |

### Key Insight:
Models with prior grades perform best, but early-warning models are more useful for intervention.

---

## 📊 Visualizations
Model performance comparisons:

- Accuracy Comparison  
- ROC-AUC Comparison  

*(See included graphs in repository)*

---

## 💡 Key Takeaways
- Machine learning can accurately predict student success  
- There is a tradeoff between **accuracy and early intervention**  
- Early-warning models provide actionable insights despite lower accuracy  

---

## 🏫 Policy Implications
Schools can use these models to:
- Identify at-risk students early  
- Provide targeted tutoring  
- Monitor attendance and engagement  
- Improve resource allocation  

---

## 📂 Project Structure
student-success-ml-project/
│
├── Final_Paper.docx
├── student_success_model.py
├── presentation.pptx
├── poster.pptx
├── accuracy_chart.png
├── roc_chart.png
└── README.md

---

## 👤 Author
Bailey Reisinger  

---

## 🚀 Future Improvements
- Test additional models (SVM, neural networks)  
- Incorporate real-time classroom data  
- Explore fairness and bias in predictions  
