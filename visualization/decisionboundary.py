import streamlit as st
import seaborn as sns 
import matplotlib.pyplot as plt 
import numpy as np 

def decision_Plot(model, x_train, y_train):
    fig, ax = plt.subplots()
  
    x_min, x_max = x_train[:,0].min()-1 , x_train[:,0].max()+1
    y_min, y_max = x_train[:,1].min()-1 , x_train[:,1].max()+1

    h = 0.02
    
    xx,yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h)
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    Z = model.predict(grid_points)
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3)

    classes = np.unique(y_train)
    for cls in classes:
        ax.scatter(
            x_train[y_train == cls, 0],
            x_train[y_train == cls , 1],
            label = f'Class: {cls}',
            edgecolors='black'
        )
    plt.xlabel('feature1')
    plt.ylabel('feature2')
    ax.legend()
    st.pyplot(fig)