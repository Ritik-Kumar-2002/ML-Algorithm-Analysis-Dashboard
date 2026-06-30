
import streamlit as st
import matplotlib.pyplot as plt 
import seaborn as sns 
import numpy as np


def plot_dataset(X, Y):
    fig, ax = plt.subplots()
    classes = np.unique(Y)
    for cls in classes:
        ax.scatter(
            X[Y == cls, 0],
            X[Y == cls , 1],
            label = f'Class: {cls}'
        )
    plt.xlabel('feature1')
    plt.ylabel('feature2')
    ax.legend()
    st.pyplot(fig)