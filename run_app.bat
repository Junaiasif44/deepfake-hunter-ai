@echo off
cd /d "C:\Users\User\Desktop\Deepfake Hunter 2.0"
call venv\Scripts\activate
start http://localhost:8501
streamlit run app.py
