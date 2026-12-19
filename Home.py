import streamlit as st
from streamlit_extras.switch_page_button import switch_page
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
import plotly.express as px
st.set_page_config(page_title="Loan Approve",)


import pickle
import streamlit as st
import matplotlib.pyplot as plt


pickle_in = open("model_k.pkl", "rb")
model = pickle.load(pickle_in)

def predict_output(dependents, education, self_employed, income, loan_amount, loan_term, cibil_score,
                    residential_assets_value, commercial_assets_value, luxury_assets_value, bank_asset_value):
    education_numeric = education_mapping_dict[education]
    self_employed_numeric = self_employed_mapping_dict[self_employed]

    prediction = model.predict([[dependents, education_numeric, self_employed_numeric, income, loan_amount, loan_term,
                                 cibil_score, residential_assets_value, commercial_assets_value, luxury_assets_value,
                                 bank_asset_value]])
    return prediction[0]

html_temp = """
<div style ="background-color: skyblue; padding: 10px">
    <h2 style="color: white; text-align:center;">Loan Approval Prediction</h2>
</div>
"""

st.markdown(html_temp, unsafe_allow_html=True)

education_mapping_dict = {
    'Graduate': 0,
    'Not Graduate': 1,
}
self_employed_mapping_dict = {
    'No': 0,
    'Yes': 1,
}

st.write("&nbsp;")

col1, col2, col3= st.columns(3)

with col1:
    loan_id = st.text_input("Name of Applicant *")
    education = st.selectbox("Education *", list(education_mapping_dict.keys()))
    income = st.text_input("Income (INR) *")
    dependents = st.text_input("Number of Dependents *")
with col2:
    loan_amount = st.text_input("Loan Amount (INR) *")
    loan_term = st.text_input("Loan Term (Year) *")
    cibil_score = st.text_input("CIBIL Score *")
    self_employed = st.selectbox("Is Self Employed? *", list(self_employed_mapping_dict.keys()))   
with col3:
    residential_assets_value = st.text_input("Residential Assets Value (INR) *" )    
    commercial_assets_value = st.text_input("Commercial Assets Value (INR) *")
    luxury_assets_value = st.text_input("Luxury Assets Value (INR) *" )
    bank_asset_value = st.text_input("Bank Asset Value (INR) *" )
loan_status = ""
show_plot = False
approval_results = {'Approved': 0, 'Rejected': 0}
col4,col5,col6 = st.columns([5,6,6])

with col5:
    if st.button("Predict"):
        loan_status = predict_output(dependents, education, self_employed, income, loan_amount, loan_term, cibil_score,
                                    residential_assets_value, commercial_assets_value, luxury_assets_value, bank_asset_value)
        if loan_status == 0:
            st.success("Loan Approved!")
        else:
            st.error("Loan Rejected!")
        df = pd.read_csv("C:\\Users\\Kishan\\Desktop\\strem\\loan_approval_dataset.csv")
        df = df.dropna()
        df1 = df.copy()
        df['education'] = df['education'].map({" Graduate":0," Not Graduate":1})
        df['self_employed'] = df['self_employed'].map({" No":0," Yes":1})
        df['loan_status'] = df['loan_status'].map({" Approved":1," Rejected":0})    
        x = df.drop(['loan_id','loan_status'], axis=1)
        y = df['loan_status']
        train_x, test_x, train_y, test_y = train_test_split(x, y, random_state=20, test_size=0.30, stratify=y)
        pred_y = model.predict(test_x)
        score = precision_score(test_y, pred_y)
        score_0 = round((1 - score),3)
        data = {'Prediction': ['Correct', 'Incorrect'], 'Probability': [score,score_0]}
        df = pd.DataFrame(data)
        
        
        if loan_status == 0:
            title_value = f'Loan Approval Probability is {score_0}'
        else:
            title_value = f'Loan Rejection Probability is {score_0}'
                    
        # score = accuracy_score(test_y, pred_y)
            # Display the pie chart using Plotly Express without legend and with white background for 'Incorrect'
        fig = px.pie(values=[score, 1 - score], names=['Correct', 'Incorrect'], color_discrete_sequence=['green', 'white'], labels='Probability')
        fig.update_traces(textinfo='none' )  
        fig.update_layout(font=dict(color='#FFFFFF'), title=(title_value))
        fig.update_layout(showlegend=False)
        fig.update_layout(width=290, height=400)
        # st.plotly_chart(fig)
                    
        # # Display the pie chart using Plotly Express without legend and with white background for 'Incorrect'
        # fig = px.pie(df, values='Probability', names='Prediction', title=title_value,
        #             color_discrete_sequence=['green', 'white'],  # 'Correct' in green, 'Incorrect' in white
        #             labels={'Prediction': 'Probability'},  # Hide the 'Probability' label on the chart
        #             )
        # # fig.update_traces(textinfo='label+percent', pull=[0.1, 0])  # Hide labels on the pie chart

        # # Hide legend
        # fig.update_traces(textinfo=None)
        # # fig.update_layout(font=dict(color='#F0F2F6'))
        # fig.update_layout(showlegend=False)
        # fig.update_layout(width=290, height=400,)
        st.sidebar.plotly_chart(fig)

with col6:
    if st.button("View Dashboard"):
        switch_page("Dashboard")


