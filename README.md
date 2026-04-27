# 🎓 Predicting Student Success in Mathematics Using Machine Learning

## 📌 Project Overview
Can we identify students at risk of failing math *before it's too late*?

This project uses machine learning to predict whether a student will pass or fail a mathematics course. The goal is to support **early intervention strategies** that improve student outcomes.

---

## 🎯 The Problem
Mathematics is cumulative—students who fall behind early rarely recover.  

Schools face a critical challenge:
> How can we identify at-risk students early enough to intervene effectively?

This project reframes that challenge as a **predictive modeling problem**.

---

## 🧠 Approach
I built and compared two machine learning models:

- **Logistic Regression** → interpretable, probability-based predictions  
- **Decision Tree** → rule-based, easy-to-explain patterns  

### Two Modeling Strategies:
1. **Full Model**
   - Includes prior grades (G1, G2)
   - Maximizes predictive accuracy  

2. **Early-Warning Model**
   - Excludes prior grades  
   - Designed for real-world early intervention  

---

## 📊 Data
- 📁 Source: UCI Student Performance Dataset  
- 🎯 Target: Pass (G3 ≥ 10) vs Fail (G3 < 10)

### Key Features:
- Study time  
- Absences  
- Past failures  
- Parental education  
- Internet access  

---

## 📈 Results

| Model | Accuracy | ROC-AUC |
|------|--------|--------|
| Logistic Regression (Full) | 0.88 | 0.91 |
| Decision Tree (Full) | 0.85 | 0.87 |
| Logistic Regression (Early) | 0.73 | 0.76 |
| Decision Tree (Early) | 0.70 | 0.73 |

---

## 📊 Model Performance Visualizations

### Accuracy Comparison
![Accuracy Chart](accuracy_chart.png)

### ROC-AUC Comparison
![ROC Chart](roc_chart.png)

---

## 🔍 Key Insight (This is the important part)
The most accurate models rely on prior grades—but that creates a **real-world limitation**:

> By the time grades are available, it may already be too late to intervene.

This reveals a critical tradeoff:

⚖️ **Accuracy vs. Actionability**

- High accuracy → less useful timing  
- Lower accuracy → more useful for early intervention  

---

## 💡 Real-World Impact
This model could help schools:

- 🚨 Identify at-risk students early  
- 📚 Provide targeted tutoring  
- 📉 Reduce failure rates  
- 📊 Allocate resources more effectively  

---

## 🧪 Technical Implementation
- Python (pandas, numpy)  
- scikit-learn  
- Train/test split (70/30)  
- Evaluation metrics:
  - Accuracy  
  - ROC-AUC  
  - Confusion Matrix  

👉 Full annotated code included in repository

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


---

## 🚀 What I Would Do Next
- Test additional models (SVM, neural networks)  
- Incorporate real-time classroom data  
- Explore fairness and bias in predictions  
- Build a dashboard for educators  

---

## 👤 About Me
I am a mathematics educator applying machine learning to improve student outcomes and decision-making in education.

---

## ⭐ Why This Project Matters
This project goes beyond prediction—it focuses on **when predictions are useful**, not just how accurate they are.

That distinction is what makes machine learning valuable in real-world decision-making.
