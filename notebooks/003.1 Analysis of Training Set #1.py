# Databricks notebook source
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from datetime import datetime
from pyspark.sql import functions as F
from pyspark.sql.functions import col, count
plt.style.use('ggplot')
sns.set(font_scale=1.2)

print("Starting results analysis...")

#  paths
run_id = "run_1743271248" 
base_path = "abfss://ci-temp@vac20dlsvdweastprod01.dfs.core.usgovcloudapi.net/askva_inquiry_classification"
model_path = f"{base_path}/model_development"
checkpoint_path = f"{model_path}/checkpoints"

print(f"Analyzing results for run: {run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Loading Results Data
# MAGIC

# COMMAND ----------

# function to load JSON from DBFS
def load_json_from_dbfs(path):
    """Load JSON data from a path in DBFS"""
    try:
        # file content
        file_content = dbutils.fs.head(path)
        # parse JSON
        data = json.loads(file_content)
        return data
    except Exception as e:
        print(f"Error loading JSON from {path}: {str(e)}")
        return None

# load summary results
try:
    final_results = load_json_from_dbfs(f"{checkpoint_path}/{run_id}_final_results.json")
    if not final_results:
        raise ValueError("Could not load final results")
    
    print("\nSuccessfully loaded final results")
    
    # extract summary data
    summary_data = final_results.get('summary', {})
    fold_results = final_results.get('fold_results', {})
    
    # load cross validation results as df
    cv_results_path = f"{model_path}/{run_id}_cross_validation_results"
    cv_results_df = spark.read.format("csv").option("header", "true").load(cv_results_path).toPandas()
    
    print("\nCross-validation summary:")
    display(cv_results_df)
    
    # load misclassification data for each dataset + fold
    misclassified_data = {}
    
    datasets = ['balanced', 'noisy', 'mixed']
    for dataset in datasets:
        misclassified_data[dataset] = {}
        for fold in range(1, 4):
            try:
                misclass_path = f"{model_path}/misclassified_{dataset}_fold_{fold}"
                misclass_df = spark.read.format("csv").option("header", "true").load(misclass_path).toPandas()
                misclassified_data[dataset][f"fold_{fold}"] = misclass_df
                print(f"Loaded {len(misclass_df)} misclassifications for {dataset}, fold {fold}")
            except Exception as e:
                print(f"Could not load misclassifications for {dataset}, fold {fold}: {str(e)}")
    
except Exception as e:
    print(f"Error loading results: {str(e)}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Performance Metrics Analysis

# COMMAND ----------

#  string columns to numeric types
cv_results_df['Mean_Accuracy'] = pd.to_numeric(cv_results_df['Mean_Accuracy'])
cv_results_df['Accuracy_StdDev'] = pd.to_numeric(cv_results_df['Accuracy_StdDev'])
cv_results_df['Mean_F1'] = pd.to_numeric(cv_results_df['Mean_F1'])
cv_results_df['F1_StdDev'] = pd.to_numeric(cv_results_df['F1_StdDev'])

# create comprehensive metrics visualization
plt.figure(figsize=(14, 8))

# plot accuracy comparison
plt.subplot(1, 2, 1)
sns.barplot(x='Dataset', y='Mean_Accuracy', data=cv_results_df, palette='viridis')
plt.title('Mean Accuracy by Dataset Type')
plt.ylim(0, 1.0)
plt.ylabel('Accuracy')
plt.grid(True, alpha=0.3)

# add error bars
for i, row in enumerate(cv_results_df.itertuples()):
    plt.errorbar(i, row.Mean_Accuracy, yerr=row.Accuracy_StdDev, color='black', capsize=5)

# plot F1 score comparison
plt.subplot(1, 2, 2)
sns.barplot(x='Dataset', y='Mean_F1', data=cv_results_df, palette='viridis')
plt.title('Mean F1 Score by Dataset Type')
plt.ylim(0, 1.0)
plt.ylabel('F1 Score')
plt.grid(True, alpha=0.3)

# add error bars
for i, row in enumerate(cv_results_df.itertuples()):
    plt.errorbar(i, row.Mean_F1, yerr=row.F1_StdDev, color='black', capsize=5)

plt.tight_layout()
display(plt.gcf())

# calculate performance degradation
if len(cv_results_df) >= 3:
    print("\n" + "="*50)
    print("    PERFORMANCE DEGRADATION ANALYSIS")
    print("="*50)
    
    balanced_acc = cv_results_df[cv_results_df['Dataset'] == 'balanced']['Mean_Accuracy'].values[0]
    noisy_acc = cv_results_df[cv_results_df['Dataset'] == 'noisy']['Mean_Accuracy'].values[0]
    mixed_acc = cv_results_df[cv_results_df['Dataset'] == 'mixed']['Mean_Accuracy'].values[0]
    
    balanced_f1 = cv_results_df[cv_results_df['Dataset'] == 'balanced']['Mean_F1'].values[0]
    noisy_f1 = cv_results_df[cv_results_df['Dataset'] == 'noisy']['Mean_F1'].values[0]
    mixed_f1 = cv_results_df[cv_results_df['Dataset'] == 'mixed']['Mean_F1'].values[0]
    
    print(f"Accuracy - Clean → Noisy degradation: {(balanced_acc - noisy_acc)*100:.2f}%")
    print(f"Accuracy - Clean → Mixed degradation: {(balanced_acc - mixed_acc)*100:.2f}%")
    print(f"F1 Score - Clean → Noisy degradation: {(balanced_f1 - noisy_f1)*100:.2f}%")
    print(f"F1 Score - Clean → Mixed degradation: {(balanced_f1 - mixed_f1)*100:.2f}%")
    
    # visualize degradation
    plt.figure(figsize=(10, 6))
    degradation_data = pd.DataFrame({
        'Comparison': ['Clean → Noisy', 'Clean → Mixed'],
        'Accuracy Degradation': [(balanced_acc - noisy_acc)*100, (balanced_acc - mixed_acc)*100],
        'F1 Score Degradation': [(balanced_f1 - noisy_f1)*100, (balanced_f1 - mixed_f1)*100]
    })
    
    degradation_melted = pd.melt(degradation_data, 
                                id_vars=['Comparison'], 
                                value_vars=['Accuracy Degradation', 'F1 Score Degradation'],
                                var_name='Metric', value_name='Degradation %')
    
    sns.barplot(x='Comparison', y='Degradation %', hue='Metric', data=degradation_melted)
    plt.title('Performance Degradation Analysis')
    plt.ylabel('Degradation (%)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    display(plt.gcf())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Misclassification Analysis

# COMMAND ----------

# analyze error patterns across datasets
print("\n" + "="*50)
print("    MISCLASSIFICATION ANALYSIS")
print("="*50)

def analyze_misclassifications(dataset_name, misclass_data):
    """Analyze misclassification patterns for a dataset"""
    print(f"\n=== {dataset_name.upper()} Dataset Misclassification Analysis ===")
    
    # combine misclassifications from all folds
    all_misclass = pd.concat(list(misclass_data.values()))
    
    # top misclassified categories
    misclass_counts = all_misclass.groupby('True Category').size().reset_index(name='Count')
    misclass_counts = misclass_counts.sort_values('Count', ascending=False)
    
    print("\nTop 5 Misclassified Categories:")
    display(misclass_counts.head(5))
    
    # most common misclassification pairs
    misclass_pairs = all_misclass.groupby(['True Category', 'Predicted Category']).size().reset_index(name='Count')
    misclass_pairs = misclass_pairs.sort_values('Count', ascending=False)
    
    print("\nTop 5 Misclassification Pairs:")
    display(misclass_pairs.head(5))
    
    # confusion matrix for top categories
    top_categories = misclass_counts.head(8)['True Category'].tolist()
    confusion_data = all_misclass[all_misclass['True Category'].isin(top_categories) & 
                                all_misclass['Predicted Category'].isin(top_categories)]
    
    confusion_matrix = pd.crosstab(
        confusion_data['True Category'], 
        confusion_data['Predicted Category'],
        normalize='index'
    )
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(confusion_matrix, annot=True, cmap='Blues', fmt='.2f', linewidths=.5)
    plt.title(f'Confusion Matrix for Top Categories - {dataset_name.capitalize()} Dataset')
    plt.ylabel('True Category')
    plt.xlabel('Predicted Category')
    plt.tight_layout()
    display(plt.gcf())
    
    # additional analysis for noisy dataset
    if dataset_name == 'noisy' and 'Original Category' in all_misclass.columns:
        print("\nOriginal to Predicted Category Analysis:")
        original_pred = all_misclass.groupby(['Original Category', 'Predicted Category']).size().reset_index(name='Count')
        original_pred = original_pred.sort_values('Count', ascending=False)
        display(original_pred.head(5))
        
    return misclass_counts, misclass_pairs

# run analysis for each dataset
for dataset in misclassified_data:
    if misclassified_data[dataset]:
        analyze_misclassifications(dataset, misclassified_data[dataset])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Category-Specific Performance Analysis

# COMMAND ----------

# # Examine the structure of a metrics file
# sample_path = f"{checkpoint_path}/{run_id}_metrics_fold_1_balanced.json"
# sample_metrics = load_json_from_dbfs(sample_path)
# print("Available keys:", list(sample_metrics.keys()))
# if 'report' not in sample_metrics:
#     print("No 'report' key found.")

# COMMAND ----------

# # Calculate per-category performance
# print("\n" + "="*50)
# print("    CATEGORY-SPECIFIC PERFORMANCE")
# print("="*50)

# # Function to extract per-category metrics from fold results
# def get_category_metrics(dataset_name):
#     """Extract per-category metrics from model evaluation results"""
#     category_metrics = {}
    
#     for fold in range(1, 4):
#         try:
#             metrics_path = f"{checkpoint_path}/{run_id}_metrics_fold_{fold}_{dataset_name}.json"
#             metrics_data = load_json_from_dbfs(metrics_path)
            
#             if not metrics_data:
#                 continue
                
#             # Extract per-category metrics if available
#             if 'report' in metrics_data:
#                 report = metrics_data['report']
#                 for category, cat_metrics in report.items():
#                     if isinstance(cat_metrics, dict) and category not in ['macro avg', 'weighted avg', 'accuracy']:
#                         if category not in category_metrics:
#                             category_metrics[category] = []
#                         category_metrics[category].append({
#                             'precision': cat_metrics.get('precision', 0),
#                             'recall': cat_metrics.get('recall', 0),
#                             'f1-score': cat_metrics.get('f1-score', 0),
#                             'support': cat_metrics.get('support', 0)
#                         })
#         except Exception as e:
#             print(f"Error extracting metrics for {dataset_name}, fold {fold}: {str(e)}")
    
#     # Average metrics across folds
#     avg_metrics = {}
#     for category, metrics_list in category_metrics.items():
#         if metrics_list:
#             avg_metrics[category] = {
#                 'precision': np.mean([m['precision'] for m in metrics_list]),
#                 'recall': np.mean([m['recall'] for m in metrics_list]),
#                 'f1-score': np.mean([m['f1-score'] for m in metrics_list]),
#                 'support': np.mean([m['support'] for m in metrics_list])
#             }
    
#     return avg_metrics

# # Get per-category metrics for each dataset
# per_category_metrics = {}
# for dataset in ['balanced', 'noisy', 'mixed']:
#     metrics = get_category_metrics(dataset)
#     if metrics:
#         per_category_metrics[dataset] = metrics
        
#         # Convert to DataFrame for display
#         metrics_df = pd.DataFrame.from_dict(metrics, orient='index')
#         metrics_df = metrics_df.sort_values('f1-score', ascending=False)
        
#         print(f"\n{dataset.upper()} Dataset - Per-Category Performance:")
#         display(metrics_df)
        
#         # Visualize category performance
#         plt.figure(figsize=(14, 10))
        
#         # Plot f1-scores
#         metrics_df = metrics_df.sort_values('f1-score')
#         plt.barh(metrics_df.index, metrics_df['f1-score'], color='skyblue')
#         plt.xlabel('F1 Score')
#         plt.title(f'F1 Score by Category - {dataset.capitalize()} Dataset')
#         plt.xlim(0, 1.0)
#         plt.grid(True, alpha=0.3)
#         plt.tight_layout()
#         display(plt.gcf())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Error Analysis on Difficult Examples

# COMMAND ----------

# # Debug misclassified data
# print("Checking misclassified_data structure:")
# print(f"Keys in misclassified_data: {list(misclassified_data.keys())}")
# for dataset_name in misclassified_data:
#     print(f"Dataset: {dataset_name}")
#     print(f"Fold keys: {list(misclassified_data[dataset_name].keys()) if misclassified_data[dataset_name] else 'Empty'}")

# COMMAND ----------

# # Analyze examples with low confidence scores
# print("\n" + "="*50)
# print("    DIFFICULT EXAMPLES ANALYSIS")
# print("="*50)

# # Function to extract difficult examples
# def extract_difficult_examples(dataset_name, misclass_data, threshold=0.7):
#     """Extract and analyze examples with low confidence scores"""
#     # Combine misclassifications from all folds
#     all_misclass = pd.concat(list(misclass_data.values()))
    
#     # Filter for low confidence predictions
#     low_conf = all_misclass[all_misclass['Confidence Score'] < threshold]
#     low_conf = low_conf.sort_values('Confidence Score')
    
#     print(f"\n{dataset_name.upper()} Dataset - Low Confidence Misclassifications (<{threshold}):")
#     print(f"Total examples: {len(low_conf)} ({len(low_conf)/len(all_misclass):.2%} of all misclassifications)")
    
#     # Distribution of low confidence examples by category
#     low_conf_by_cat = low_conf.groupby('True Category').size().reset_index(name='Count')
#     low_conf_by_cat = low_conf_by_cat.sort_values('Count', ascending=False)
    
#     print("\nCategories with most low-confidence predictions:")
#     display(low_conf_by_cat.head(5))
    
#     # Sample difficult examples
#     if len(low_conf) > 0:
#         print("\nSample difficult examples:")
#         sample = low_conf.head(5)
#         for i, row in enumerate(sample.itertuples()):
#             print(f"\nExample {i+1}:")
#             print(f"True Category: {row.__getattribute__('True Category')}")
#             print(f"Predicted Category: {row.__getattribute__('Predicted Category')}")
#             print(f"Confidence Score: {row.__getattribute__('Confidence Score'):.4f}")
#             print(f"Description: {row.Description[:200]}..." if len(row.Description) > 200 else f"Description: {row.Description}")
    
#     return low_conf

# # Analyze difficult examples for each dataset
# for dataset in misclassified_data:
#     if misclassified_data[dataset]:
#         extract_difficult_examples(dataset, misclassified_data[dataset])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Cross-Dataset Performance Comparison

# COMMAND ----------

# # Compare performance across datasets for specific categories
# print("\n" + "="*50)
# print("    CROSS-DATASET CATEGORY PERFORMANCE")
# print("="*50)

# if per_category_metrics:
#     # Get common categories across datasets
#     common_categories = set()
#     for dataset, metrics in per_category_metrics.items():
#         common_categories.update(metrics.keys())
    
#     common_categories = list(common_categories)
    
#     # Create comparison dataframe
#     comparison_data = []
#     for category in common_categories:
#         for dataset, metrics in per_category_metrics.items():
#             if category in metrics:
#                 comparison_data.append({
#                     'Category': category,
#                     'Dataset': dataset,
#                     'F1 Score': metrics[category]['f1-score'],
#                     'Precision': metrics[category]['precision'],
#                     'Recall': metrics[category]['recall']
#                 })
    
#     comparison_df = pd.DataFrame(comparison_data)
    
#     # Find categories with largest performance gap
#     pivot_f1 = comparison_df.pivot(index='Category', columns='Dataset', values='F1 Score')
    
#     if 'balanced' in pivot_f1.columns and 'noisy' in pivot_f1.columns:
#         pivot_f1['balanced_noisy_gap'] = pivot_f1['balanced'] - pivot_f1['noisy']
        
#         top_gap_categories = pivot_f1.sort_values('balanced_noisy_gap', ascending=False)
        
#         print("\nCategories with largest performance gap (Balanced vs. Noisy):")
#         display(top_gap_categories[['balanced', 'noisy', 'balanced_noisy_gap']].head(5))
        
#         # Visualize top performance gaps
#         plt.figure(figsize=(12, 8))
        
#         top_5_categories = top_gap_categories.head(5).index
#         gap_data = comparison_df[comparison_df['Category'].isin(top_5_categories)]
        
#         sns.barplot(x='Category', y='F1 Score', hue='Dataset', data=gap_data)
#         plt.title('F1 Score Comparison for Categories with Largest Performance Gap')
#         plt.xticks(rotation=45, ha='right')
#         plt.ylim(0, 1.0)
#         plt.grid(True, alpha=0.3)
#         plt.tight_layout()
#         display(plt.gcf())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conclusion

# COMMAND ----------

# generate overall conclusions
print("\n" + "="*50)
print("    CONCLUSIONS AND RECOMMENDATIONS")
print("="*50)

print("\nKey Findings:")

# overall performance
balanced_acc = cv_results_df[cv_results_df['Dataset'] == 'balanced']['Mean_Accuracy'].values[0]
noisy_acc = cv_results_df[cv_results_df['Dataset'] == 'noisy']['Mean_Accuracy'].values[0]
mixed_acc = cv_results_df[cv_results_df['Dataset'] == 'mixed']['Mean_Accuracy'].values[0]

print(f"1. Overall model performance: {balanced_acc:.2%} accuracy on balanced data")
print(f"2. Model robustness to noise: {noisy_acc:.2%} accuracy on noisy data ({(balanced_acc - noisy_acc)*100:.2f}% degradation)")
print(f"3. Performance on mixed data: {mixed_acc:.2%} accuracy on mixed data ({(balanced_acc - mixed_acc)*100:.2f}% degradation)")

# category-specific findings
if per_category_metrics and 'balanced' in per_category_metrics:
    balanced_metrics = per_category_metrics['balanced']
    sorted_cats = sorted(balanced_metrics.items(), key=lambda x: x[1]['f1-score'], reverse=True)
    
    print("\n4. Best performing categories:")
    for cat, metrics in sorted_cats[:3]:
        print(f"   - {cat}: {metrics['f1-score']:.2%} F1 score")
    
    print("\n5. Categories needing improvement:")
    for cat, metrics in sorted_cats[-3:]:
        print(f"   - {cat}: {metrics['f1-score']:.2%} F1 score")

# misclassification patterns
print("\n6. Common misclassification patterns:")
if 'balanced' in misclassified_data and misclassified_data['balanced']:
    all_misclass = pd.concat(list(misclassified_data['balanced'].values()))
    top_pairs = all_misclass.groupby(['True Category', 'Predicted Category']).size().reset_index(name='Count')
    top_pairs = top_pairs.sort_values('Count', ascending=False)
    
    for i, (_, row) in enumerate(top_pairs.head(3).iterrows()):
        print(f"   - {row['True Category']} → {row['Predicted Category']}: {row['Count']} occurrences")

print("\nRecommendations:")
print("1. Focus improvement efforts on categories with lowest F1 scores")
print("2. Add more training examples for categories with high misclassification rates")
print("3. Consider adding category-specific features to help distinguish commonly confused categories")
print("4. Evaluate potential preprocessing improvements for noisy text descriptions")
print("5. Investigate instances of low confidence predictions to identify potential edge cases")

# save conclusions to file
save_path = f"{model_path}/{run_id}_analysis_summary.txt"
with open("/tmp/analysis_summary.txt", "w") as f:
    f.write("ASKVA INQUIRY CATEGORY CLASSIFICATION - ANALYSIS SUMMARY\n")
    f.write("="*80 + "\n\n")
    f.write(f"Run ID: {run_id}\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    
    f.write("PERFORMANCE METRICS\n")
    f.write("-"*80 + "\n")
    f.write(f"Balanced dataset accuracy: {balanced_acc:.4f}\n")
    f.write(f"Noisy dataset accuracy: {noisy_acc:.4f}\n")
    f.write(f"Mixed dataset accuracy: {mixed_acc:.4f}\n")
    f.write(f"Performance degradation (balanced → noisy): {(balanced_acc - noisy_acc)*100:.2f}%\n\n")
    
dbutils.fs.cp("file:/tmp/analysis_summary.txt", save_path)
print(f"\nAnalysis summary saved to: {save_path}")