import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from knn_from_scratch import (
    KNNClassifier,
    KNNRegressor,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_squared_error, mean_absolute_error, r2_score
)


def load_sample_datasets():
    """Load built-in classification and regression datasets for demonstration."""
    datasets = {}
    
    try:
        from sklearn.datasets import load_iris
        iris = load_iris()
        datasets['Iris (Classification)'] = {
            'data': pd.DataFrame(iris.data, columns=iris.feature_names),
            'target': iris.target,
            'target_names': iris.target_names,
            'description': 'Iris dataset - 3 classes, 4 features',
            'type': 'classification'
        }
        
        datasets['Iris Binary (Classification)'] = {
            'data': pd.DataFrame(iris.data[iris.target != 2], columns=iris.feature_names),
            'target': iris.target[iris.target != 2],
            'target_names': iris.target_names[:2],
            'description': 'Iris dataset (setosa vs versicolor) - 2 classes, 4 features',
            'type': 'classification'
        }
    except ImportError:
        pass
    
    try:
        from sklearn.datasets import load_breast_cancer
        cancer = load_breast_cancer()
        datasets['Breast Cancer (Classification)'] = {
            'data': pd.DataFrame(cancer.data, columns=cancer.feature_names),
            'target': cancer.target,
            'target_names': cancer.target_names,
            'description': 'Breast cancer diagnostic dataset - binary classification',
            'type': 'classification'
        }
    except ImportError:
        pass
    
    try:
        from sklearn.datasets import load_wine
        wine = load_wine()
        datasets['Wine (Classification)'] = {
            'data': pd.DataFrame(wine.data, columns=wine.feature_names),
            'target': wine.target,
            'target_names': wine.target_names,
            'description': 'Wine dataset - 3 classes, 13 features',
            'type': 'classification'
        }
    except ImportError:
        pass
    
    try:
        from sklearn.datasets import load_diabetes
        diabetes = load_diabetes()
        datasets['Diabetes (Regression)'] = {
            'data': pd.DataFrame(diabetes.data, columns=diabetes.feature_names),
            'target': diabetes.target,
            'target_names': None,
            'description': 'Diabetes dataset - regression task, 10 features',
            'type': 'regression'
        }
    except ImportError:
        pass
    
    try:
        from sklearn.datasets import fetch_california_housing
        housing = fetch_california_housing()
        datasets['California Housing (Regression)'] = {
            'data': pd.DataFrame(housing.data, columns=housing.feature_names),
            'target': housing.target,
            'target_names': None,
            'description': 'California housing dataset - regression task, 8 features',
            'type': 'regression'
        }
    except ImportError:
        pass
    
    return datasets


def create_confusion_matrix_plot(cm, class_names):
    """Create confusion matrix heatmap."""
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=[str(c) for c in class_names],
        y=[str(c) for c in class_names],
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 16},
        showscale=True
    ))
    
    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted Label',
        yaxis_title='True Label',
        width=500,
        height=500
    )
    
    return fig


def create_probability_distribution_plot(y_true, y_proba, n_classes):
    """Create probability distribution plot for the predicted class."""
    if n_classes == 2:
        df_plot = pd.DataFrame({
            'Probability': y_proba[:, 1],
            'True Class': [f'Class {y}' for y in y_true]
        })
        
        fig = px.histogram(
            df_plot, x='Probability', color='True Class',
            nbins=30, barmode='overlay',
            title='Predicted Probability Distribution (Class 1)',
            labels={'Probability': 'Predicted Probability for Class 1'}
        )
        
        fig.add_vline(x=0.5, line_dash="dash", line_color="red",
                      annotation_text="Decision Threshold")
    else:
        max_proba = np.max(y_proba, axis=1)
        df_plot = pd.DataFrame({
            'Max Probability': max_proba,
            'True Class': [f'Class {y}' for y in y_true]
        })
        
        fig = px.histogram(
            df_plot, x='Max Probability', color='True Class',
            nbins=30, barmode='overlay',
            title='Maximum Predicted Probability Distribution',
            labels={'Max Probability': 'Maximum Predicted Probability'}
        )
    
    fig.update_layout(width=700, height=500)
    return fig


def create_roc_curve_plot(y_true, y_proba, n_classes):
    """Create ROC curve plot for binary classification."""
    if n_classes != 2:
        return None
    
    thresholds = np.linspace(0, 1, 100)
    tpr_list = []
    fpr_list = []
    
    for threshold in thresholds:
        y_pred = (y_proba[:, 1] >= threshold).astype(int)
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        tpr_list.append(tpr)
        fpr_list.append(fpr)
    
    auc = np.trapz(tpr_list, fpr_list)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=fpr_list, y=tpr_list,
        mode='lines',
        name=f'ROC Curve (AUC = {abs(auc):.3f})',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title='ROC Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        width=700,
        height=500
    )
    
    return fig


def create_class_distribution_plot(y_train, y_test, target_names):
    """Create bar plot showing class distribution in train and test sets."""
    train_counts = np.bincount(y_train.astype(int))
    test_counts = np.bincount(y_test.astype(int))
    
    df_plot = pd.DataFrame({
        'Class': list(target_names) * 2,
        'Count': list(train_counts) + list(test_counts),
        'Set': ['Train'] * len(train_counts) + ['Test'] * len(test_counts)
    })
    
    fig = px.bar(
        df_plot, x='Class', y='Count', color='Set',
        barmode='group',
        title='Class Distribution in Train and Test Sets'
    )
    
    fig.update_layout(width=600, height=400)
    return fig


def create_decision_boundary_plot(X, y, model, feature_names):
    """Create decision boundary plot for 2D data."""
    if X.shape[1] != 2:
        return None
    
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    fig = go.Figure()
    
    fig.add_trace(go.Contour(
        x=np.arange(x_min, x_max, h),
        y=np.arange(y_min, y_max, h),
        z=Z,
        colorscale='Viridis',
        showscale=True,
        opacity=0.5,
        colorbar=dict(title="Predicted Class")
    ))
    
    unique_classes = np.unique(y)
    for class_val in unique_classes:
        mask = y == class_val
        fig.add_trace(go.Scatter(
            x=X[mask, 0],
            y=X[mask, 1],
            mode='markers',
            name=f'Class {class_val}',
            marker=dict(size=8, line=dict(width=1, color='white'))
        ))
    
    fig.update_layout(
        title='Decision Boundary',
        xaxis_title=feature_names[0],
        yaxis_title=feature_names[1],
        width=700,
        height=500
    )
    
    return fig


def create_prediction_plot(y_true, y_pred):
    """Create scatter plot of true vs predicted values for regression."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=y_true,
        y=y_pred,
        mode='markers',
        name='Predictions',
        marker=dict(size=8, opacity=0.6)
    ))
    
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title='True vs Predicted Values',
        xaxis_title='True Values',
        yaxis_title='Predicted Values',
        width=700,
        height=500
    )
    
    return fig


def create_residual_plot(y_true, y_pred):
    """Create residual plot for regression."""
    residuals = y_true - y_pred
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=y_pred,
        y=residuals,
        mode='markers',
        marker=dict(size=8, opacity=0.6)
    ))
    
    fig.add_hline(y=0, line_dash="dash", line_color="red")
    
    fig.update_layout(
        title='Residual Plot',
        xaxis_title='Predicted Values',
        yaxis_title='Residuals',
        width=700,
        height=500
    )
    
    return fig


def create_feature_space_2d(X, y, feature_names, target_names, task_type):
    """Create 2D scatter plot of feature space."""
    if X.shape[1] != 2:
        return None
    
    if task_type == 'classification':
        df_plot = pd.DataFrame({
            feature_names[0]: X[:, 0],
            feature_names[1]: X[:, 1],
            'Class': [str(target_names[int(val)] if target_names is not None else f'Class {int(val)}') for val in y]
        })
        
        fig = px.scatter(
            df_plot,
            x=feature_names[0],
            y=feature_names[1],
            color='Class',
            title='2D Feature Space Visualization',
            width=800,
            height=600
        )
        
        fig.update_traces(marker=dict(size=8, opacity=0.7, line=dict(width=0.5, color='white')))
    else:
        df_plot = pd.DataFrame({
            feature_names[0]: X[:, 0],
            feature_names[1]: X[:, 1],
            'Target': y
        })
        
        fig = px.scatter(
            df_plot,
            x=feature_names[0],
            y=feature_names[1],
            color='Target',
            title='2D Feature Space Visualization',
            width=800,
            height=600,
            color_continuous_scale='Viridis'
        )
        
        fig.update_traces(marker=dict(size=8, opacity=0.7, line=dict(width=0.5, color='white')))
    
    return fig


def create_feature_space_3d(X, y, feature_names, target_names, task_type):
    """Create 3D scatter plot of feature space."""
    if X.shape[1] != 3:
        return None
    
    if task_type == 'classification':
        df_plot = pd.DataFrame({
            feature_names[0]: X[:, 0],
            feature_names[1]: X[:, 1],
            feature_names[2]: X[:, 2],
            'Class': [str(target_names[int(val)] if target_names is not None else f'Class {int(val)}') for val in y]
        })
        
        fig = px.scatter_3d(
            df_plot,
            x=feature_names[0],
            y=feature_names[1],
            z=feature_names[2],
            color='Class',
            title='3D Feature Space Visualization',
            width=900,
            height=700
        )
        
        fig.update_traces(marker=dict(size=5, opacity=0.7, line=dict(width=0.3, color='white')))
    else:
        df_plot = pd.DataFrame({
            feature_names[0]: X[:, 0],
            feature_names[1]: X[:, 1],
            feature_names[2]: X[:, 2],
            'Target': y
        })
        
        fig = px.scatter_3d(
            df_plot,
            x=feature_names[0],
            y=feature_names[1],
            z=feature_names[2],
            color='Target',
            title='3D Feature Space Visualization',
            width=900,
            height=700,
            color_continuous_scale='Viridis'
        )
        
        fig.update_traces(marker=dict(size=5, opacity=0.7, line=dict(width=0.3, color='white')))
    
    fig.update_layout(scene=dict(
        xaxis_title=feature_names[0],
        yaxis_title=feature_names[1],
        zaxis_title=feature_names[2]
    ))
    
    return fig


def main():
    st.set_page_config(
        page_title="KNN from Scratch",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🎯 K-Nearest Neighbors from Scratch")
    st.markdown("An implementation of K-Nearest Neighbors algorithm built from scratch using NumPy")
    
    st.sidebar.header("Data Selection")
    
    data_source = st.sidebar.radio(
        "Choose data source:",
        ["Built-in Datasets", "Upload CSV"]
    )
    
    df = None
    target = None
    target_names = None
    dataset_name = ""
    task_type = None
    
    if data_source == "Built-in Datasets":
        datasets = load_sample_datasets()
        
        if not datasets:
            st.error("No built-in datasets available. Please install scikit-learn.")
            return
        
        dataset_choice = st.sidebar.selectbox(
            "Select dataset:",
            list(datasets.keys())
        )
        
        if dataset_choice:
            dataset = datasets[dataset_choice]
            df = dataset['data']
            target = dataset['target']
            target_names = dataset['target_names']
            dataset_name = dataset_choice
            task_type = dataset['type']
            
            st.sidebar.info(f"**{dataset_choice}**\n\n{dataset['description']}")
    
    elif data_source == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=['csv'])
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            dataset_name = uploaded_file.name
            
            if len(df.columns) > 1:
                target_col = st.sidebar.selectbox(
                    "Select target column:",
                    list(df.columns)
                )
                
                task_type = st.sidebar.radio(
                    "Select task type:",
                    ["classification", "regression"]
                )
                
                if target_col:
                    target = df[target_col].values
                    df = df.drop(columns=[target_col])
                    
                    if task_type == 'classification':
                        unique_classes = np.unique(target)
                        target_names = unique_classes
                    else:
                        target_names = None
    
    if df is not None and target is not None:
        st.header(f"Dataset: {dataset_name}")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Samples", df.shape[0])
        with col2:
            st.metric("Features", df.shape[1])
        with col3:
            if task_type == 'classification':
                n_classes = len(np.unique(target))
                st.metric("Classes", n_classes)
            else:
                st.metric("Task", "Regression")
        
        with st.expander("Dataset Preview"):
            preview_df = df.copy()
            preview_df['Target'] = target
            st.dataframe(preview_df.head(10))
        
        # Feature Space Visualization
        st.subheader("📊 Feature Space Visualization")
        st.markdown("Visualize how your data is distributed in feature space. Select 2 or 3 features to see the data points.")
        
        viz_col1, viz_col2 = st.columns([2, 1])
        
        with viz_col2:
            st.markdown("**Select Features:**")
            
            available_features = list(df.columns)
            
            viz_feature_1 = st.selectbox(
                "Feature 1 (X-axis)",
                available_features,
                index=0,
                key="viz_feat_1"
            )
            
            viz_feature_2 = st.selectbox(
                "Feature 2 (Y-axis)",
                available_features,
                index=min(1, len(available_features) - 1),
                key="viz_feat_2"
            )
            
            use_3d = st.checkbox("Add 3rd dimension", value=False)
            
            if use_3d:
                viz_feature_3 = st.selectbox(
                    "Feature 3 (Z-axis)",
                    available_features,
                    index=min(2, len(available_features) - 1),
                    key="viz_feat_3"
                )
        
        with viz_col1:
            if use_3d:
                # Create 3D visualization
                if viz_feature_1 == viz_feature_2 or viz_feature_1 == viz_feature_3 or viz_feature_2 == viz_feature_3:
                    st.warning("⚠️ Please select 3 different features for 3D visualization.")
                else:
                    selected_features = [viz_feature_1, viz_feature_2, viz_feature_3]
                    X_viz = df[selected_features].values
                    fig_3d = create_feature_space_3d(X_viz, target, selected_features, target_names, task_type)
                    st.plotly_chart(fig_3d, use_container_width=True)
                    
                    st.info("""
                    **3D Feature Space:**
                    - Each point represents a sample in your dataset
                    - Colors represent different classes (classification) or target values (regression)
                    - Rotate the plot by dragging to see different angles
                    - Well-separated clusters suggest KNN will perform well
                    """)
            else:
                # Create 2D visualization
                if viz_feature_1 == viz_feature_2:
                    st.warning("⚠️ Please select 2 different features for 2D visualization.")
                else:
                    selected_features = [viz_feature_1, viz_feature_2]
                    X_viz = df[selected_features].values
                    fig_2d = create_feature_space_2d(X_viz, target, selected_features, target_names, task_type)
                    st.plotly_chart(fig_2d, use_container_width=True)
                    
                    st.info("""
                    **2D Feature Space:**
                    - Each point represents a sample in your dataset
                    - Colors represent different classes (classification) or target values (regression)
                    - Well-separated clusters suggest KNN will perform well
                    - Overlapping classes may be harder to classify
                    """)
        
        st.markdown("---")
        
        st.subheader("Model Configuration")
        
        feature_selection = st.multiselect(
            "Select features (leave empty for all):",
            list(df.columns),
            default=[]
        )
        
        if len(feature_selection) == 0:
            feature_selection = list(df.columns)
        
        X = df[feature_selection].values
        y = target
        
        from sklearn.model_selection import train_test_split
        test_size = st.slider("Test set size", 0.1, 0.5, 0.2, 0.05)
        
        if task_type == 'classification':
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
        
        st.markdown("#### KNN Parameters")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            n_neighbors = st.number_input(
                "Number of Neighbors (k)",
                min_value=1,
                max_value=50,
                value=5,
                step=1,
                help="Number of nearest neighbors to consider"
            )
        
        with col2:
            metric = st.selectbox(
                "Distance Metric",
                ["euclidean", "manhattan", "minkowski"],
                help="Metric to use for distance computation"
            )
        
        with col3:
            weights = st.selectbox(
                "Weights",
                ["uniform", "distance"],
                help="Weight function used in prediction"
            )
        
        if metric == "minkowski":
            p = st.slider(
                "Minkowski Parameter (p)",
                min_value=1,
                max_value=5,
                value=3,
                step=1,
                help="Power parameter for Minkowski distance"
            )
        else:
            p = 2
        
        if st.button("Fit Model", type="primary"):
            with st.spinner(f"Fitting KNN {task_type.capitalize()} model (storing training data)..."):
                if task_type == 'classification':
                    model = KNNClassifier(
                        n_neighbors=n_neighbors,
                        metric=metric,
                        weights=weights,
                        p=p
                    )
                else:
                    model = KNNRegressor(
                        n_neighbors=n_neighbors,
                        metric=metric,
                        weights=weights,
                        p=p
                    )
                
                # KNN doesn't "train" - it just stores the training data
                model.fit(X_train, y_train)
                
                # Only predict on test set (predicting on training set is misleading for KNN)
                y_test_pred = model.predict(X_test)
                
                st.session_state['model'] = model
                st.session_state['X_train'] = X_train
                st.session_state['X_test'] = X_test
                st.session_state['y_train'] = y_train
                st.session_state['y_test'] = y_test
                st.session_state['y_test_pred'] = y_test_pred
                st.session_state['feature_names'] = feature_selection
                st.session_state['task_type'] = task_type
                
                if task_type == 'classification':
                    y_test_proba = model.predict_proba(X_test)
                    st.session_state['y_test_proba'] = y_test_proba
                    st.session_state['target_names'] = target_names
                    st.session_state['n_classes'] = len(np.unique(y))
                
                st.success("Model fitted successfully! KNN stores the training data and is ready to make predictions.")
        
        if 'model' in st.session_state:
            model = st.session_state['model']
            X_train = st.session_state['X_train']
            X_test = st.session_state['X_test']
            y_train = st.session_state['y_train']
            y_test = st.session_state['y_test']
            y_test_pred = st.session_state['y_test_pred']
            feature_names = st.session_state['feature_names']
            task_type = st.session_state['task_type']
            
            st.header("Model Performance")
            
            st.info("ℹ️ **Note:** KNN is a lazy learner that doesn't train in the traditional sense. It simply stores the training data and makes predictions by finding nearest neighbors. The metrics below show performance on the **test set** only.")
            
            if task_type == 'classification':
                y_test_proba = st.session_state['y_test_proba']
                target_names = st.session_state['target_names']
                n_classes = st.session_state['n_classes']
                
                average_type = 'binary' if n_classes == 2 else 'macro'
                
                test_acc = accuracy_score(y_test, y_test_pred)
                test_precision = precision_score(y_test, y_test_pred, average=average_type)
                test_recall = recall_score(y_test, y_test_pred, average=average_type)
                test_f1 = f1_score(y_test, y_test_pred, average=average_type)
                
                st.subheader("Classification Metrics (Test Set)")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Accuracy", f"{test_acc:.4f}")
                with col2:
                    st.metric("Precision", f"{test_precision:.4f}")
                with col3:
                    st.metric("Recall", f"{test_recall:.4f}")
                with col4:
                    st.metric("F1 Score", f"{test_f1:.4f}")
                
                st.markdown("---")
                
                st.subheader("Visualizations")
                
                tab_names = ["Confusion Matrix", "Probability Distribution", "Class Distribution"]
                
                if n_classes == 2:
                    tab_names.append("ROC Curve")
                
                if len(feature_names) == 2:
                    tab_names.append("Decision Boundary")
                
                viz_tabs = st.tabs(tab_names)
                
                tab_idx = 0
                
                with viz_tabs[tab_idx]:
                    cm = confusion_matrix(y_test, y_test_pred)
                    fig_cm = create_confusion_matrix_plot(cm, target_names)
                    st.plotly_chart(fig_cm, width='stretch')
                    
                    st.info("""
                    **Confusion Matrix:**
                    - Shows the distribution of actual vs predicted classifications
                    - Diagonal elements show correct predictions
                    - Off-diagonal elements show misclassifications
                    """)
                tab_idx += 1
                
                with viz_tabs[tab_idx]:
                    fig_prob = create_probability_distribution_plot(y_test, y_test_proba, n_classes)
                    st.plotly_chart(fig_prob, width='stretch')
                    
                    st.info("""
                    **Probability Distribution:**
                    - Shows the distribution of predicted probabilities
                    - Good separation indicates confident predictions
                    - Overlap indicates uncertain predictions
                    """)
                tab_idx += 1
                
                with viz_tabs[tab_idx]:
                    fig_class = create_class_distribution_plot(y_train, y_test, target_names)
                    st.plotly_chart(fig_class, width='stretch')
                    
                    st.info("""
                    **Class Distribution:**
                    - Shows the distribution of classes in train and test sets
                    - Should be balanced for best results
                    - Stratified split helps maintain class proportions
                    """)
                tab_idx += 1
                
                if n_classes == 2:
                    with viz_tabs[tab_idx]:
                        fig_roc = create_roc_curve_plot(y_test, y_test_proba, n_classes)
                        if fig_roc:
                            st.plotly_chart(fig_roc, width='stretch')
                            
                            st.info("""
                            **ROC Curve:**
                            - Shows trade-off between true positive rate and false positive rate
                            - Area Under Curve (AUC) summarizes overall performance
                            - AUC = 0.5 is random, AUC = 1.0 is perfect
                            - Closer to top-left corner is better
                            """)
                    tab_idx += 1
                
                if len(feature_names) == 2:
                    with viz_tabs[tab_idx]:
                        fig_boundary = create_decision_boundary_plot(
                            X_test, y_test, model, feature_names
                        )
                        if fig_boundary:
                            st.plotly_chart(fig_boundary, width='stretch')
                            
                            st.info("""
                            **Decision Boundary:**
                            - Shows how KNN separates different classes
                            - Colors represent predicted regions
                            - Points show actual data samples
                            - Smoother boundaries with higher k values
                            """)
            
            else:
                test_mse = mean_squared_error(y_test, y_test_pred)
                test_mae = mean_absolute_error(y_test, y_test_pred)
                test_r2 = r2_score(y_test, y_test_pred)
                
                st.subheader("Regression Metrics (Test Set)")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("MSE", f"{test_mse:.4f}")
                with col2:
                    st.metric("MAE", f"{test_mae:.4f}")
                with col3:
                    st.metric("R² Score", f"{test_r2:.4f}")
                
                st.markdown("---")
                
                st.subheader("Visualizations")
                
                viz_tabs = st.tabs(["Prediction Plot", "Residual Plot"])
                
                with viz_tabs[0]:
                    fig_pred = create_prediction_plot(y_test, y_test_pred)
                    st.plotly_chart(fig_pred, width='stretch')
                    
                    st.info("""
                    **Prediction Plot:**
                    - Shows true values vs predicted values
                    - Points closer to the diagonal line indicate better predictions
                    - Spread from diagonal indicates prediction error
                    """)
                
                with viz_tabs[1]:
                    fig_resid = create_residual_plot(y_test, y_test_pred)
                    st.plotly_chart(fig_resid, width='stretch')
                    
                    st.info("""
                    **Residual Plot:**
                    - Shows residuals (errors) vs predicted values
                    - Random scatter around zero indicates good model fit
                    - Patterns suggest model might be missing important information
                    """)
    
    else:
        st.info("Please select a data source from the sidebar to get started!")
        
        st.markdown("""
        ### About K-Nearest Neighbors
        
        K-Nearest Neighbors (KNN) is a simple, instance-based **lazy learning** algorithm that:
        - Makes predictions based on the k nearest training examples
        - Uses distance metrics to find nearest neighbors
        - Can be used for both classification and regression tasks
        - Is non-parametric (makes no assumptions about data distribution)
        
        **Why "Lazy Learning"?**
        - **No training phase**: KNN doesn't learn parameters or build a model
        - **Just stores data**: The "fit" step only memorizes the training examples
        - **Computation at prediction time**: All work happens when making predictions
        - **No training accuracy**: Since there's no training, only test/validation metrics matter
        
        **Advantages:**
        - Simple to understand and implement
        - Naturally handles multi-class problems
        - Effective for non-linear decision boundaries
        - Adapts well to local patterns in data
        
        **Disadvantages:**
        - Slow predictions (must compare to all training samples)
        - Sensitive to irrelevant features
        - Requires careful choice of k and distance metric
        - Memory intensive (stores all training data)
        
        **Key Parameters:**
        - **n_neighbors (k)**: Number of neighbors to consider
        - **metric**: Distance metric (euclidean, manhattan, minkowski)
        - **weights**: How to weight neighbors (uniform or by distance)
        - **p**: Power parameter for Minkowski distance
        
        **Distance Metrics:**
        - **Euclidean**: Standard straight-line distance
        - **Manhattan**: Sum of absolute differences
        - **Minkowski**: Generalized distance (p=1 is Manhattan, p=2 is Euclidean)
        """)


if __name__ == "__main__":
    main()

