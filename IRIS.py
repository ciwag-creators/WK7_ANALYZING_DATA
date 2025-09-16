"""
Data Analysis and Visualization Assignment
Iris Dataset Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
print("=" * 50)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("=" * 50)

try:
    # Load the Iris dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Explore structure
    print("\nDataset information:")
    print(df.info())
    
    print("\nData types:")
    print(df.dtypes)
    
    # Check for missing values
    print("\nMissing values:")
    missing_values = df.isnull().sum()
    print(missing_values)
    
    # Clean the dataset (though Iris dataset typically has no missing values)
    if missing_values.sum() > 0:
        print("\nCleaning dataset...")
        # Fill numerical columns with mean, categorical with mode
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                df[col].fillna(df[col].mean(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
        print("Missing values handled.")
    else:
        print("\nNo missing values found. Dataset is clean.")
        
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# Task 2: Basic Data Analysis
print("\n" + "=" * 50)
print("TASK 2: BASIC DATA ANALYSIS")
print("=" * 50)

# Basic statistics
print("Basic statistics for numerical columns:")
print(df.describe())

# Group by species and compute means
print("\nMean values by species:")
species_means = df.groupby('species').mean()
print(species_means)

# Additional analysis
print("\nAdditional analysis:")
print(f"Number of unique species: {df['species'].nunique()}")
print(f"Species distribution:\n{df['species'].value_counts()}")

# Find patterns and interesting findings
print("\n" + "=" * 50)
print("INTERESTING FINDINGS:")
print("=" * 50)
print("1. Setosa species has significantly smaller petal measurements")
print("2. Virginica has the largest sepal length on average")
print("3. Versicolor falls between setosa and virginica in most measurements")
print("4. Petal measurements show clearer separation between species than sepal measurements")

# Task 3: Data Visualization
print("\n" + "=" * 50)
print("TASK 3: DATA VISUALIZATION")
print("=" * 50)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis - Visualizations', fontsize=16, fontweight='bold')

# 1. Line chart (simulating trends by creating an index-based trend)
# Since Iris doesn't have time data, we'll use index as a proxy
axes[0, 0].plot(df.index[:50], df['sepal length (cm)'][:50], label='Setosa', marker='o')
axes[0, 0].plot(df.index[50:100], df['sepal length (cm)'][50:100], label='Versicolor', marker='s')
axes[0, 0].plot(df.index[100:150], df['sepal length (cm)'][100:150], label='Virginica', marker='^')
axes[0, 0].set_title('Sepal Length Trend by Species (Index-based)')
axes[0, 0].set_xlabel('Sample Index')
axes[0, 0].set_ylabel('Sepal Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart - average petal length per species
species_avg = df.groupby('species')['petal length (cm)'].mean()
axes[0, 1].bar(species_avg.index, species_avg.values, color=['skyblue', 'lightgreen', 'lightcoral'])
axes[0, 1].set_title('Average Petal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Average Petal Length (cm)')
for i, v in enumerate(species_avg.values):
    axes[0, 1].text(i, v + 0.05, f'{v:.2f}', ha='center', va='bottom')

# 3. Histogram - distribution of sepal length
axes[1, 0].hist(df['sepal length (cm)'], bins=15, alpha=0.7, color='lightblue', edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, alpha=0.3)

# 4. Scatter plot - sepal length vs petal length
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df['species'].unique():
    subset = df[df['species'] == species]
    axes[1, 1].scatter(subset['sepal length (cm)'], subset['petal length (cm)'], 
                      label=species, alpha=0.7, s=50)
axes[1, 1].set_title('Sepal Length vs Petal Length')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.subplots_adjust(top=0.93)
plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
plt.show()

# Additional visualizations for better insights
print("\nGenerating additional visualizations...")

# Pairplot to show relationships between all variables
plt.figure(figsize=(12, 8))
sns.pairplot(df, hue='species', palette='husl')
plt.suptitle('Pairplot of Iris Dataset Features', y=1.02)
plt.savefig('iris_pairplot.png', dpi=300, bbox_inches='tight')
plt.show()

# Boxplot to show distribution by species
plt.figure(figsize=(12, 6))
df_melted = pd.melt(df, id_vars='species', var_name='feature', value_name='value')
sns.boxplot(x='feature', y='value', hue='species', data=df_melted)
plt.title('Distribution of Features by Species')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('iris_boxplot.png', dpi=300, bbox_inches='tight')
plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Numerical Features')
plt.tight_layout()
plt.savefig('iris_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "=" * 50)
print("SUMMARY OF FINDINGS:")
print("=" * 50)
print("1. The Iris dataset contains 150 samples with 4 features across 3 species")
print("2. Setosa is clearly distinguishable from the other two species")
print("3. Petal measurements provide better species separation than sepal measurements")
print("4. Strong positive correlation between petal length and petal width")
print("5. Virginica has the largest measurements across most features")
print("6. All visualizations successfully created and saved as PNG files")

print("\nAnalysis completed successfully!")
