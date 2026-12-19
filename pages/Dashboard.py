import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
 
st.set_page_config(layout="wide")
 
html_temp = """
<div style ="background-color: skyblue; padding: 1px">
<h2 style ="color: black; text-align:center;">Loan Approval Visualization </h2>
</div>
    """
st.markdown(html_temp, unsafe_allow_html=True)
 
df = pd.read_csv("C:\\Users\\Kishan\\Desktop\\strem\\loan_approval_dataset.csv")
 
df = df.dropna()

df1 = df.copy()

df['education'] = df['education'].map({" Graduate":0," Not Graduate":1})
df['self_employed'] = df['self_employed'].map({" No":0," Yes":1})
df['loan_status'] = df['loan_status'].map({" Approved":1," Rejected":0})
 
x = df.drop(['loan_id','loan_status'], axis=1)
y = df['loan_status']


train_x, test_x, train_y, test_y = train_test_split(x, y, random_state=20, test_size=0.30, stratify=y)
 
 
from sklearn.ensemble import ExtraTreesClassifier
model = ExtraTreesClassifier()
model.fit(train_x, train_y)
 
feat_importances = pd.Series(model.feature_importances_, index=x.columns)
top_features = feat_importances.nlargest(10)

top_features = top_features[::-1]

top_features_df = pd.DataFrame({'Features': top_features.index, 'Importance': top_features.values})

# Creating a bar chart using Plotly Express
fig = px.bar(top_features_df, x='Importance', y='Features', orientation='h', title='Top 10 Feature Importances')

fig.update_layout(width=550,height=350,xaxis_title='Importance',yaxis_title='Features', title_x=0.2)
df1 = df.select_dtypes(include='number')
 
df_num = df1.drop(labels=["loan_status"], axis=1).columns.tolist()
 
fig1 = px.scatter(df, x="loan_term", y="loan_amount", color="loan_status")

# Highlighted point using plotly.graph_objects
highlighted_point = px.scatter(df[250:251],x="loan_term", y="loan_amount").update_traces(marker=dict(symbol='circle',size=20, color='magenta'),).data[0]

# Add the highlighted point to the scatter plot
plt.figure(figsize=(4, 2))
fig1.add_trace(highlighted_point)
fig1.update_layout(xaxis=dict(dtick=2,) , width=550,height=350, title="Relation between Loan Term and Loan Amount", title_x=0.2,title_y=0.9,
                   xaxis_title="loan Term", yaxis_title= "loan Amount")

col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(fig)
 
with col2:
    st.plotly_chart(fig1)
 
col3, col4 = st.columns(2)
 
with col3:
    loan_status_0 = df[df['loan_status'] == 0]
    loan_status_1 = df[df['loan_status'] == 1]

    # Plotly figure
    fig = px.histogram(df, x='cibil_score', color='loan_status', nbins=10, barmode='overlay',
                    labels={'cibil_score': 'CIBIL Score', 'loan_status': 'Loan Status'},
                    title='Relation between CIBIL Score and Loan Status', color_discrete_sequence=['blue', 'red'])

    # Update layout for better readability
    fig.update_layout(xaxis_title_text='CIBIL Score', yaxis_title_text='Number of Applicant', legend_title_text='Loan Status', bargap=0.2, width=500, height=350,
                      title_x=0.2, title_y=0.95, )

    # Show the figure using Streamlit
    st.plotly_chart(fig)      
 
with col4:
    df = pd.read_csv("C:\\Users\\Kishan\\Desktop\\strem\\loan_approval_dataset.csv")
    df['Income_Avg'] = df['income'].mean()
    df["Avg all assets value"] = (df['commercial_assets_value']+ df['luxury_assets_value']+ df['bank_asset_value']+ df['residential_assets_value'])/4
    average_asset_value = df['Avg all assets value'].mean()

# Create a new column 'Asset_Condition' based on the condition
    df['Asset_Condition'] = df['Avg all assets value'].apply(lambda x: 'Assets value Above Avg. ' if x > average_asset_value else 'Assets value below Avg.')
    fig = px.sunburst(df, path=['Asset_Condition','loan_status'],values='Avg all assets value' ,color='loan_status',color_discrete_sequence=['Blue','red'])
    fig.update_layout(width=625,height=425, title="Relation between Average Assets Value and Loan Status",title_x=0.2, title_y=0.95, )
    st.plotly_chart(fig)