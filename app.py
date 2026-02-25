import streamlit as st
import pandas as pd
import pickle

# Function to create a download link for a DataFrame as a CSV file
def get_binary_file_downloader_html(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="predictions.csv">Download Predictions CSV</a>'
    return href

st.title("Heart Disease Predictor")
tab1, tab2, tab3 = st.tabs(['Predict', 'Bulk Predict', 'Model Information'])

with tab1:

    age = st.number_input("Age (years)", min_value=0, max_value=150)
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type",
                              ["Atypical Angina", "Non-Anginal Pain",
                               "Asymptomatic", "Typical Angina"])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
    cholesterol = st.number_input("Serum Cholesterol (mm/dl)", min_value=0)
    fasting_bs = st.selectbox("Fasting Blood Sugar", ["<= 120 mg/dl", "> 120 mg/dl"])
    resting_ecg = st.selectbox("Resting ECG Results",
                               ["Normal", "ST-T Wave Abnormality",
                                "Left Ventricular Hypertrophy"])
    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=202)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0)
    st_slope = st.selectbox("Slope of Peak Exercise ST Segment",
                            ["Upsloping", "Flat", "Downsloping"])

    fasting_bs = 1 if fasting_bs == "> 120 mg/dl" else 0
    exercise_angina = 1 if exercise_angina == "Yes" else 0

    input_data = pd.DataFrame({
        'Age': [age],
        'RestingBP': [resting_bp],
        'Cholesterol': [cholesterol],
        'FastingBS': [fasting_bs],
        'MaxHR': [max_hr],
        'Oldpeak': [oldpeak],
        'Sex_M': [1 if sex == "Male" else 0],
        'ChestPainType_ATA': [1 if chest_pain == "Atypical Angina" else 0],
        'ChestPainType_NAP': [1 if chest_pain == "Non-Anginal Pain" else 0],
        'ChestPainType_TA': [1 if chest_pain == "Typical Angina" else 0],
        'RestingECG_Normal': [1 if resting_ecg == "Normal" else 0],
        'RestingECG_ST': [1 if resting_ecg == "ST-T Wave Abnormality" else 0],
        'ExerciseAngina_Y': [exercise_angina],
        'ST_Slope_Flat': [1 if st_slope == "Flat" else 0],
        'ST_Slope_Up': [1 if st_slope == "Upsloping" else 0]
    })

    algonames = ['Decision Trees', 'Logistic Regression',
                 'Random Forest', 'Support Vector Machine',
                 'GridRandom']

    modelnames = ['tree.pkl', 'LogisticRegression.pkl',
              'RandomForest.pkl', 'SVM.pkl', 'gridf.pkl']


    def predict_heart_disease(data):
        predictions = []
        for modelname in modelnames:
            with open(modelname, "rb") as file:
                model = pickle.load(file)
                prediction = model.predict(data)
                predictions.append(prediction)
        return predictions

    if st.button("Submit"):
        st.subheader("Results")
        st.markdown('---------------------')
        result = predict_heart_disease(input_data)

        for i in range(len(result)):
            st.subheader(algonames[i])
            if result[i][0] == 0:
                st.success("No heart disease detected")
            else:
                st.error("Heart disease detected")
            st.markdown('---------------------')

with tab2:
    st.subheader("Upload CSV for Bulk Prediction")
    
    st.subheader('Instructions to note before uploading the file:')
    st.info("""
    1. No NaN values allowed.
    2. Total 11 features in this order ('Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope').
    3. Check the spellings of the feature names.
    4. Feature values conventions:
        - Age: age of the patient [years]
        - Sex: sex of the patient [0: Male, 1: Female]
        - ChestPainType: chest pain type [3: Typical Angina, 0: Atypical Angina, 1: Non-Anginal Pain, 2: Asymptomatic]
        - RestingBP: resting blood pressure [mm Hg]
        - Cholesterol: serum cholesterol [mm/dl]
        - FastingBS: fasting blood sugar [1: if FastingBS > 120 mg/dl, 0: otherwise]
        - RestingECG: resting electrocardiogram results [0: Normal, 1: having ST-T wave abnormality, 2: left ventricular hypertrophy]
        - MaxHR: maximum heart rate achieved [Numeric value between 60 and 202]
        - ExerciseAngina: exercise-induced angina [1: Yes, 0: No]
        - Oldpeak: oldpeak = ST [Numeric value measured in depression]
        - ST_Slope: the slope of the peak exercise ST segment [0: upsloping, 1: flat, 2: downsloping]
    """)

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        input_data = pd.read_csv(uploaded_file)
        model = pickle.load(open('LogisticRegression.pkl', "rb"))

        expected_column = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope']

        if set(expected_column) != set(input_data.columns):

            input_data['prediction LR'] = ''

            for i in range(len(input_data)):
                arr = input_data.iloc[i,:-1].values
                input_data['prediction LR'][i] = model.predict([arr])[0]
            input_data.to_csv("predictedheartLR.csv")


            st.subheader("Predictions: ")
            st.write(input_data)

            st.markdown(get_binary_file_downloader_html(input_data), unsafe_allow_html=True)
        else:
            st.error("Please make sure the uploaded CSV file has the correct columns .")

    else:
        st.info("Upload a CSV file to get predictions.")

with tab3:
    # st.subheader("Model Information")
    # st.write("This app uses the following machine learning models:")
    # st.write("- Decision Tree")
    # st.write("- Logistic Regression")
    # st.write("- Random Forest")
    # st.write("- Support Vector Machine")
    # st.write("- Grid Search Random Forest")
    import plotly.express as px
    data = {'Decision Tree': 80.97, 'Logistic Regression': 85.86, 'Random Forest': 84.23, 'Support Vector Machine': 84.22, 'Grid Search Random Forest': 89.75}
    models = list(data.keys())
    accuracies = list(data.values())
    df= pd.DataFrame(list(zip(models, accuracies)), columns=['Model', 'Accuracy'])
    fig = px.bar(df, x='Model', y='Accuracy', title='Model Accuracies')
    st.plotly_chart(fig)
