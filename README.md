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

---

## 🤖 Methods
- Logistic Regression  
- Decision Tree  

Two approaches:
- Full model (includes prior grades)
- Early-warning model (excludes prior grades)

---

## 📈 Results

| Model | Accuracy | ROC-AUC |
|------|--------|--------|
| Logistic Regression (G1,G2) | 0.88 | 0.91 |
| Decision Tree (G1,G2) | 0.85 | 0.87 |
| Logistic Regression (Early) | 0.73 | 0.76 |
| Decision Tree (Early) | 0.70 | 0.73 |

---

## 📊 Visualizations

### Accuracy Comparison
![Accuracy Chart](accuracy_chart.png)

### ROC-AUC Comparison
![ROC Chart](roc_chart.png)

---

## 💡 Key Takeaways
- Machine learning can accurately predict student success  
- Tradeoff between accuracy and early intervention  
- Early-warning models provide actionable insights  

---

## 🏫 Policy Implications
- Identify at-risk students early  
- Provide tutoring and support  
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
- Try SVM or neural networks  
- Add real-time student data  
- Explore fairness in predictions  
