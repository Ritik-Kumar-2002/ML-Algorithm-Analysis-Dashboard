# Import Libraries

import streamlit as st

# Import train test split and accuracy score
from sklearn.model_selection import train_test_split
from metrices.evaluation import classification_metrices

# Import library
import matplotlib.pyplot as plt 

# Import dataset
from dataset.dataset_generator import generate_dataset

# Import model
from models.KNN import train_KNN_model
from models.linearRegression import train_linearRegression_model
from models.logisticRegression import train_logisticRegression_model
from models.SupportVectorMachine import train_SVM_model

# Import Visuals
from visualization.PlotData import plot_dataset
from visualization.decisionboundary import decision_Plot

st.set_page_config(
    page_title="ML Algorithm Analysis Dashboard",
    page_icon="🤖",
    layout='wide',
    initial_sidebar_state="expanded"
)
#D7B5B5
st.markdown('<h1 style="font-weight:800; color: #D7B5B5;">ML Algorithm Analysis Dashboard</h1>', unsafe_allow_html=True)



supported_models = {
    'Linear': ['Linear Regression'],
    'Binary': ['SVM', 'Logistic Regression', 'KNN'],
    'Moon': ['SVM', 'KNN'],
    'Circular': ['SVM', 'KNN']
}
# Side bar
selected_model = None
dataset_type = None

with st.sidebar:
    
    # Select a dataset
    dataset_type = st.selectbox(
        'dataset',
        ['Linear', 'Binary', 'Moon', 'Circular']
    )

    # Select a Model
    selected_model = st.selectbox(
        "Select Algorithm",
        ['Linear Regression', 'SVM', 'Logistic Regression', 'KNN']
    )



with st.sidebar:
    st.subheader('Hyperparameter')

    if selected_model == 'Linear Regression':
        st.write('No Parameter Required!')

    elif selected_model == 'Logistic Regression':
        C = st.slider(
            "Regularization (C) ",
            min_value= 0.01, 
            max_value=10.0,
            value = 1.0,
            step = 0.01
        )

    elif selected_model == 'KNN':
        neighbor= st.slider(
            "Number of Neighbors (K)",
            min_value=1,
            max_value=21,
            value=1,
            step = 1
        )

    elif selected_model == 'SVM':
        C = st.slider(
            "Regularization (C) ",
            min_value= 0.01,
            max_value=10.0,
            value = 1.0,
            step=0.01
        )

    run_Algorithm = st.button("Run Algorithm")


# Generate a Dataset
X,Y = generate_dataset(dataset_type)

# -----------------------------------------------------------------------------------------------------------------------------------------------------

# ================== || Split the dataset || ====================
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# =================== || Input Output Column || ===================

train_col, test_col = st.columns(2)
with train_col:
    st.metric(
        label= 'Training Sample',
        value = len(x_train)
    )
with test_col:
    st.metric(
        label= 'Testing Sample',
        value = len(x_test)
    )


# -----------------------------------------------------------------------------------------------------------------------------------------------------


# ================== || Model Training || ===================

flag= False # flag ensure model is successfully Executed on the dataset

if(run_Algorithm): # Click on Run Algorithm Button
    flag = False
    if(selected_model not in supported_models[dataset_type]):
        st.metric(
                label = 'Error!',
                value = 'Model Unfit.'
            )
    else: 
        # Model are Fit Now to calcuate the accuracy and prediction/Classification
        if ( selected_model == 'Linear Regression'):
            model =   train_linearRegression_model(x_train, y_train)
            flag = True


        elif (selected_model == 'Logistic Regression' ):
            # print('log reg calling')
            model =   train_logisticRegression_model(x_train, y_train, C)
            flag = True

        elif (selected_model == 'KNN'):
            model = train_KNN_model(x_train, y_train, neighbor)
            flag = True

        elif(selected_model == 'SVM'):
            model = train_SVM_model(x_train, y_train, C)
            flag = True
        
        y_pred = model.predict(x_test)

    # -----------------------------------------------------------------------------------------------------------------------------------------------------


    # Show Results
    st.markdown('<h5 style="font-weight:600; font-size:28px; color: #8df097;">Results</h5>', unsafe_allow_html=True)
    if (flag):
        Accuracy_col, recall_col, precision_col, f1Score_col = st.columns(4)
        response = classification_metrices(y_test, y_pred)

        with Accuracy_col:
            st.metric(
                label="Accuracy",
                value= response["accuracy"]
            )
        with recall_col:
            st.metric(
                label='Recall',
                value=response["recall"]
            )
        with precision_col:
            st.metric(
                label="Precision",
                value= response["precision"]
            )
        with f1Score_col:
            st.metric(
                label='F1 Score',
                value=response["f1Score"]
            )



# =================== || Plot a Dataset Graph || ===================
st.subheader('Visualization of the dataset')
col1, col2 = st.columns(2)

with col1 : 
    st.write('Scatter Plot')
    plot_dataset(X, Y)
with col2:
    st.write('Decision Boundary', flag)
    if(not flag): 
        st.write('Model Unfit')

    elif (run_Algorithm):
        decision_Plot(model, x_train, y_train)

