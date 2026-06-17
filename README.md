Customer Churn Prediction
📌 Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a service (churn) or continue using it. The model analyzes customer information such as age, gender, monthly charges, and tenure to identify customers at risk of leaving.

The project helps businesses improve customer retention by taking preventive actions before customers churn.

🚀 Features
Predicts customer churn using Machine Learning
User-friendly Streamlit web interface
Displays churn probability percentages
Shows customer summary
Model comparison between multiple algorithms
Interactive dashboard with modern UI
Real-time predictions
🛠️ Technologies Used
Python
Pandas
NumPy
Scikit-learn
Joblib
Streamlit
Matplotlib
📂 Project Structure
Customer-Churn-Prediction/
│
├── dataset/
│   └── churn.csv
│
├── model/
│   ├── churn_model.pkl
│   └── scaler.pkl
│
├── app.py
├── train_model.py
├── model_comparison.py
├── requirements.txt
├── .gitignore
└── README.md
⚙️ Machine Learning Workflow
Data Collection
Data Preprocessing
Feature Selection
Data Scaling
Model Training
Model Evaluation
Model Saving
Streamlit Deployment
📊 Input Features
Gender
Age
Monthly Charges
Tenure (Months)
🎯 Output

The application predicts:

Customer Will Stay ✅
Customer Will Leave ❌

It also displays:

Churn Probability
Stay Probability
Customer Summary
📈 Model Performance

The project compares multiple machine learning algorithms:

Logistic Regression
Decision Tree
Random Forest

The best-performing model is selected and saved as:

churn_model.pkl
▶️ Run Locally
Install Dependencies
pip install -r requirements.txt
Train Model
python train_model.py
Run Streamlit App
streamlit run app.py
🌐 Deployment

This project can be deployed using:

GitHub
Streamlit Community Cloud
📷 Application Preview

The application provides an interactive dashboard where users can enter customer details and instantly view churn predictions with probability scores.

🎓 Learning Outcomes
Machine Learning Classification
Data Preprocessing
Feature Engineering
Model Evaluation
Streamlit Development
GitHub Deployment
End-to-End ML Project Development
👨‍💻 Author

Venkata Dharani Neeli

GitHub: https://github.com/dharanineeli2005-ctrl

LinkedIn: https://www.linkedin.com/in/dharani-neeli-46839a349
