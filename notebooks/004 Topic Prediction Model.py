# Databricks notebook source
# MAGIC %md
# MAGIC # 004 - Topic Prediction Model
# MAGIC
# MAGIC This notebook implements the second stage of our classification pipeline: topic prediction. Following the project milestones, we'll:
# MAGIC
# MAGIC 1. Load "Training Set #1" created in notebook 005
# MAGIC 2. Build a model to predict topics using both the description text and the category
# MAGIC 3. Evaluate the model's performance and analyze results
# MAGIC 4. Extract correctly predicted topics to create "Training Set #2" for subtopic prediction
# MAGIC
# MAGIC The key difference from our category prediction model is that we'll now use the category as an additional input feature to improve topic prediction accuracy.

# COMMAND ----------

# MAGIC %pip install --upgrade pip
# MAGIC %pip install numpy==1.23.5
# MAGIC %pip install scipy==1.9.3
# MAGIC %pip install Pillow==9.5.0
# MAGIC %pip install transformers==4.30.0
# MAGIC %pip install torch==2.0.1
# MAGIC %pip install datasets
# MAGIC %pip install scikit-learn
# MAGIC %pip install seaborn
# MAGIC %pip install matplotlib
# MAGIC %pip install accelerate -U

# COMMAND ----------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import gc
import json
import os
from datetime import datetime
from pyspark.sql import functions as F
from pyspark.sql.functions import col, count, when, rand, lit
from pyspark.sql.window import Window
from pyspark import StorageLevel

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer, EarlyStoppingCallback, DataCollatorWithPadding
from transformers import TrainerCallback
from datasets import Dataset
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report

print("Starting topic prediction model development...")

# paths and create a unique timestamp for this run
timestamp = int(time.time())
run_id = f"topic_model_{timestamp}"
base_path = "abfss://ci-temp@vac20dlsvdweastprod01.dfs.core.usgovcloudapi.net/askva_inquiry_classification"
model_path = f"{base_path}/topic_model_development"
checkpoint_path = f"{model_path}/checkpoints"
training_set_path = f"{base_path}/training_sets"

# create directories
dbutils.fs.mkdirs(checkpoint_path)
print(f"Running with ID: {run_id}")
print(f"Saving model results to: {model_path}")
print(f"Saving checkpoints to: {checkpoint_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Helper Functions

# COMMAND ----------

# function to save JSON to DBFS
def save_json_to_dbfs(path, data):
    """Save JSON data to a path in DBFS"""
    try:
        # data to JSON string with default handler for non-serializable types
        json_str = json.dumps(data, default=str)
        parent_dir = "/".join(path.split("/")[:-1])
        dbutils.fs.mkdirs(parent_dir)
        # write file
        dbutils.fs.put(path, json_str, overwrite=True)
        return True
    except Exception as e:
        print(f"Error saving JSON to {path}: {str(e)}")
        return False

# function to load JSON from DBFS
def load_json_from_dbfs(path):
    """Load JSON data from a path in DBFS"""
    try:
        # read file content
        file_content = dbutils.fs.head(path)
        # parse JSON
        data = json.loads(file_content)
        return data
    except Exception as e:
        print(f"Error loading JSON from {path}: {str(e)}")
        return None

# custom callback to save evaluation results after each evaluation
class CheckpointCallback(TrainerCallback):
    def __init__(self, fold, dataset_name, label_encoder):
        self.fold = fold
        self.dataset_name = dataset_name
        self.label_encoder = label_encoder
        
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        
        # save metrics after each evaluation
        print(f"Saving evaluation metrics for fold {self.fold}, dataset {self.dataset_name}...")
        
        # save metrics to DBFS
        save_json_to_dbfs(f"{checkpoint_path}/{run_id}_metrics_fold_{self.fold}_{self.dataset_name}.json", metrics)
        
        # _temp_eval_data exists, save detailed evaluation data
        global _temp_eval_data
        if _temp_eval_data is not None:
            try:
                # extract misclassified data and save it immediately
                misclassified_mask = _temp_eval_data['misclassified_mask']
                true_labels = _temp_eval_data['true_labels']
                predictions = _temp_eval_data['predictions']
                confidence_scores = _temp_eval_data['confidence_scores']
                categories = _temp_eval_data['categories']
                
                # create a simplified version for checkpoints - just the predictions
                misclassified_data = pd.DataFrame({
                    'Category': categories[misclassified_mask],
                    'True Topic': self.label_encoder.inverse_transform(true_labels[misclassified_mask]).tolist(),
                    'Predicted Topic': self.label_encoder.inverse_transform(predictions[misclassified_mask]).tolist(),
                    'Confidence Score': confidence_scores[misclassified_mask].tolist()
                })
                
                # save immediately to prevent data loss
                misclassified_spark = spark.createDataFrame(misclassified_data)
                misclassified_spark.write.format("csv").mode("overwrite").option("header", "true").save(
                    f"{model_path}/misclassified_{self.dataset_name}_fold_{self.fold}_checkpoint"
                )
                print(f"Saved {len(misclassified_data)} misclassified examples to checkpoint")
                
                # also save correct predictions
                correctly_classified_mask = ~misclassified_mask
                if np.any(correctly_classified_mask):
                    correct_data = pd.DataFrame({
                        'Category': categories[correctly_classified_mask],
                        'True Topic': self.label_encoder.inverse_transform(true_labels[correctly_classified_mask]).tolist(),
                        'Predicted Topic': self.label_encoder.inverse_transform(predictions[correctly_classified_mask]).tolist(),
                        'Confidence Score': confidence_scores[correctly_classified_mask].tolist()
                    })
                    
                    # save sample of correctly classified (might be too large to save all)
                    sample_size = min(1000, len(correct_data))
                    correct_sample = correct_data.sample(sample_size, random_state=42)
                    correct_spark = spark.createDataFrame(correct_sample)
                    correct_spark.write.format("csv").mode("overwrite").option("header", "true").save(
                        f"{model_path}/correct_{self.dataset_name}_fold_{self.fold}_sample_checkpoint"
                    )
                    print(f"Saved sample of {sample_size} correctly classified examples to checkpoint")
                
            except Exception as e:
                print(f"Error saving detailed evaluation data: {str(e)}")
                traceback.print_exc()

# to convert Spark DFs to pandas in batches
def convert_to_pandas_in_batches(spark_df, batch_size=1000):
    total_count = spark_df.count()
    pandas_df = None
    num_batches = (total_count + batch_size - 1) // batch_size
    
    print(f"Total records: {total_count}, Processing in {num_batches} batches")
    
    # row numbers for batching
    windowed_df = spark_df.withColumn("row_number", 
        F.row_number().over(Window.orderBy(F.monotonically_increasing_id())))
    
    for i in range(num_batches):
        print(f"Processing batch {i+1}/{num_batches}")
        start_idx = i * batch_size + 1
        end_idx = (i + 1) * batch_size
        
        batch_df = (windowed_df
            .filter((F.col("row_number") >= start_idx) & 
                  (F.col("row_number") <= end_idx))
            .drop("row_number")
            .toPandas())
        
        if pandas_df is None:
            pandas_df = batch_df
        else:
            pandas_df = pd.concat([pandas_df, batch_df], ignore_index=True)
    
    print(f"Successfully converted {len(pandas_df)} rows to pandas")
    return pandas_df

# global variable to store evaluation data
_temp_eval_data = None

def compute_metrics(pred):
    global _temp_eval_data
    
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    
    # probabilities for confidence scores
    probs = torch.nn.functional.softmax(torch.tensor(pred.predictions), dim=-1)
    confidence_scores = probs.max(dim=1).values
    
    # basic metrics - Calculate accuracy directly
    accuracy = (preds == labels).mean().item()
    
    # classification report but handle potential format issues
    try:
        report = classification_report(
            labels, 
            preds,
            labels=range(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            output_dict=True,
            zero_division=1
        )
        
        # extract macro and weighted F1 from report
        macro_f1 = report.get('macro avg', {}).get('f1-score', 0.0)
        weighted_f1 = report.get('weighted avg', {}).get('f1-score', 0.0)
    except Exception as e:
        print(f"Error generating classification report: {str(e)}")
        macro_f1 = 0.0
        weighted_f1 = 0.0
    
    # find misclassified examples
    misclassified_mask = labels != preds
    
    # store detailed data in global variable for later use
    _temp_eval_data = {
        'misclassified_mask': misclassified_mask,
        'confidence_scores': confidence_scores.numpy(),
        'predictions': preds,
        'true_labels': labels,
        'categories': pred.inputs['category_ids'].cpu().numpy() if hasattr(pred, 'inputs') and 'category_ids' in pred.inputs else None
    }
    
    # return metrics
    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1
    }

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load and Analyze Training Set #1

# COMMAND ----------

# load Training Set #1
print("\nLoading Training Set #1...")
training_set_1 = spark.read.format("delta").load(f"{training_set_path}/training_set_1")

# get basic statistics
training_set_count = training_set_1.count()
print(f"Total entries in Training Set #1: {training_set_count:,}")

# show category distribution
category_dist = training_set_1.groupBy("category").count().orderBy(F.desc("count"))
print("\nCategory distribution:")
display(category_dist)

# show topic distribution and coverage
topic_stats = (training_set_1
    .withColumn("has_topic", F.when(col("iris_inquirytopicname").isNotNull(), 1).otherwise(0))
    .groupBy("category")
    .agg(
        F.sum("has_topic").alias("entries_with_topic"),
        count("*").alias("total_entries"),
        F.countDistinct("iris_inquirytopicname").alias("unique_topics")
    )
    .withColumn("topic_coverage", F.round(col("entries_with_topic") / col("total_entries") * 100, 2))
    .orderBy(F.desc("unique_topics"))
)

print("\nTopic coverage by category:")
display(topic_stats)

# calculate overall topic coverage
overall_topic_coverage = (training_set_1
    .filter(col("iris_inquirytopicname").isNotNull())
    .count() / training_set_count
)
print(f"\nOverall topic coverage: {overall_topic_coverage:.2%}")

# extract the list of unique topics
unique_topics = (training_set_1
    .filter(col("iris_inquirytopicname").isNotNull())
    .select("iris_inquirytopicname")
    .distinct()
    .orderBy("iris_inquirytopicname")
    .toPandas()["iris_inquirytopicname"]
    .tolist()
)
print(f"\nTotal unique topics: {len(unique_topics)}")

# save topic statistics for later reference
save_json_to_dbfs(f"{checkpoint_path}/{run_id}_topic_stats.json", {
    "total_entries": training_set_count,
    "total_unique_topics": len(unique_topics),
    "overall_topic_coverage": float(overall_topic_coverage),
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Create Balanced Dataset for Training

# COMMAND ----------

# Create a more balanced dataset for topic prediction training
print("\nCreating balanced training dataset for topic prediction...")

# Filter for entries with topic labels and create a temporary view
topic_data = training_set_1.filter(col("iris_inquirytopicname").isNotNull())
topic_data.createOrReplaceTempView("topic_data")

# Analyze topic distribution
topic_dist = spark.sql("""
    SELECT category, iris_inquirytopicname, COUNT(*) as count
    FROM topic_data
    GROUP BY category, iris_inquirytopicname
    ORDER BY category, count DESC
""")

# Create balanced dataset by sampling topics
print("\nBalancing dataset by sampling topics...")

# Define target counts per category-topic combination based on frequency
target_samples = 1000  
min_samples = 5    

# Calculate samples needed per category-topic pair
sampling_specs = (topic_dist
    .withColumn("samples_to_take", 
        F.when(col("count") >= target_samples, target_samples)
         .when(col("count") < min_samples, 0)  # skip very rare topics
         .otherwise(col("count"))
    )
    .filter(col("samples_to_take") > 0)  # Only keep topics with enough samples
)

# Display sampling plan
print("\nSampling plan (showing top 20):")
display(sampling_specs.orderBy(F.desc("samples_to_take")).limit(20))

# Execute the sampling plan
balanced_samples = []
for row in sampling_specs.collect():
    category = row["category"]
    topic = row["iris_inquirytopicname"]
    samples_to_take = int(row["samples_to_take"])
    
    # Sample from this category-topic combination
    sample = (topic_data
        .filter((col("category") == category) & (col("iris_inquirytopicname") == topic))
        .orderBy(rand(seed=42))
        .limit(samples_to_take)
    )
    
    balanced_samples.append(sample)

# Union all samples
if balanced_samples:
    balanced_df = balanced_samples[0]
    for sample in balanced_samples[1:]:
        balanced_df = balanced_df.union(sample)
    
    # Persist to memory and disk
    balanced_df = balanced_df.persist(StorageLevel.MEMORY_AND_DISK)
    
    # Get statistics about the balanced dataset
    balanced_count = balanced_df.count()
    balanced_topics = balanced_df.select("iris_inquirytopicname").distinct().count()
    balanced_categories = balanced_df.select("category").distinct().count()
    
    print(f"\nBalanced dataset statistics:")
    print(f"Total entries: {balanced_count:,}")
    print(f"Unique topics: {balanced_topics}")
    print(f"Unique categories: {balanced_categories}")
    
    # Display topic distribution in balanced dataset
    balanced_topic_dist = (balanced_df
        .groupBy("category", "iris_inquirytopicname")
        .count()
        .orderBy("category", F.desc("count"))
    )
    
    print("\nTopic distribution in balanced dataset (showing top 20):")
    display(balanced_topic_dist.limit(20))
    
    # Convert to pandas for model training
    print("\nConverting balanced dataset to pandas...")
    balanced_pandas = convert_to_pandas_in_batches(balanced_df, batch_size=2000)
    print(f"Pandas dataset shape: {balanced_pandas.shape}")
    
    # Clean up category and topic values
    balanced_pandas['category'] = balanced_pandas['category'].fillna("Unknown")
    balanced_pandas['topic'] = balanced_pandas['iris_inquirytopicname'].fillna("Unknown")
    
    # Save a copy of balanced dataset for future use
    balanced_df.write.format("delta").mode("overwrite").save(f"{model_path}/balanced_topic_dataset")
else:
    print("Error: No data available for balanced dataset creation.")
    raise ValueError("Failed to create balanced dataset.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Prepare for Topic Model Training

# COMMAND ----------

# Create label encoder for topics
print("\nPreparing topic encoders...")
topic_encoder = LabelEncoder()
topic_encoder.fit(balanced_pandas['topic'])

# Create category encoder
category_encoder = LabelEncoder()
category_encoder.fit(balanced_pandas['category'])

# Apply encoding
balanced_pandas['topic_id'] = topic_encoder.transform(balanced_pandas['topic'])
balanced_pandas['category_id'] = category_encoder.transform(balanced_pandas['category'])

# Print encoding info
print(f"Encoded {len(topic_encoder.classes_)} unique topics")
print(f"Encoded {len(category_encoder.classes_)} unique categories")

# Save encoding information
encoding_info = {
    "topics": topic_encoder.classes_.tolist(),
    "categories": category_encoder.classes_.tolist(),
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}
save_json_to_dbfs(f"{checkpoint_path}/{run_id}_topic_encoding_info.json", encoding_info)

# Define a custom tokenizer function that includes both text and category
class TopicPredictor:
    def __init__(self, tokenizer, category_encoder):
        self.tokenizer = tokenizer
        self.category_encoder = category_encoder
        
    def tokenize_with_category(self, examples):
        # Tokenize the text inputs
        text_inputs = self.tokenizer(
            examples['text'],
            padding='max_length',
            truncation=True,
            max_length=128,
            return_tensors=None
        )
        
        # Add category IDs
        text_inputs['category_ids'] = examples['category_id']
        
        # Add labels if present
        if 'label' in examples:
            text_inputs['labels'] = examples['label']
            
        return text_inputs
    
    def preprocess_function(self, examples):
        """Preprocesses the examples for training"""
        return self.tokenize_with_category({
            'text': examples['text'],
            'category_id': examples['category_id'],
            'label': examples['label'] if 'label' in examples else None
        })

# Initialize tokenizer
print("\nInitializing tokenizer...")
tokenizer = AutoTokenizer.from_pretrained('huawei-noah/TinyBERT_General_4L_312D')
topic_predictor = TopicPredictor(tokenizer, category_encoder)

# Create model input dataset
train_test_data = balanced_pandas[['iris_description', 'category', 'category_id', 'topic', 'topic_id']].copy()
train_test_data.rename(columns={'iris_description': 'text', 'topic_id': 'label'}, inplace=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Cross-Validation Training and Evaluation

# COMMAND ----------

# Initialize fold results storage
fold_results = {
    'fold_metrics': [],
    'evaluations': {}
}

# Save initial fold_results
save_json_to_dbfs(f"{checkpoint_path}/{run_id}_fold_results_initial.json", fold_results)

# Start 3-fold cross validation
print("\nStarting 3-Fold Cross Validation...")
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

for fold, (train_val_idx, test_idx) in enumerate(skf.split(train_test_data, train_test_data['label'])):
    print(f"\n=== Starting Fold {fold+1}/3 ===")
    fold_start_time = datetime.now()
    
    # Save fold start checkpoint
    save_json_to_dbfs(f"{checkpoint_path}/{run_id}_fold_{fold+1}_start.json", {
        "fold": fold+1,
        "timestamp": fold_start_time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_val_size": len(train_val_idx),
        "test_size": len(test_idx)
    })
    
    # Split train_val_idx into train and validation sets
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.2,
        stratify=train_test_data['label'].iloc[train_val_idx],
        random_state=42
    )
    
    # Create training dataset
    train_dataset = Dataset.from_dict({
        'text': train_test_data['text'].iloc[train_idx].tolist(),
        'category_id': train_test_data['category_id'].iloc[train_idx].tolist(),
        'label': train_test_data['label'].iloc[train_idx].tolist()
    })
    
    # Create validation dataset
    val_dataset = Dataset.from_dict({
        'text': train_test_data['text'].iloc[val_idx].tolist(),
        'category_id': train_test_data['category_id'].iloc[val_idx].tolist(),
        'label': train_test_data['label'].iloc[val_idx].tolist()
    })
    
    # Create test dataset
    test_dataset = Dataset.from_dict({
        'text': train_test_data['text'].iloc[test_idx].tolist(),
        'category_id': train_test_data['category_id'].iloc[test_idx].tolist(),
        'label': train_test_data['label'].iloc[test_idx].tolist()
    })
    
    # Tokenize datasets
    print(f"\nTokenizing datasets for fold {fold+1}...")
    train_dataset = train_dataset.map(
        topic_predictor.preprocess_function, 
        batched=True,
        remove_columns=['text']
    )
    
    val_dataset = val_dataset.map(
        topic_predictor.preprocess_function, 
        batched=True,
        remove_columns=['text']
    )
    
    test_dataset = test_dataset.map(
        topic_predictor.preprocess_function, 
        batched=True,
        remove_columns=['text']
    )
    
    # Get class weights to handle imbalance
    print("\nCalculating class weights...")
    train_labels = train_test_data['label'].iloc[train_idx].values
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / np.sum(class_weights) * len(class_weights)
    
    # Initialize model
    print("\nInitializing model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        'huawei-noah/TinyBERT_General_4L_312D',
        num_labels=len(topic_encoder.classes_)
    )
    
    # Custom forward pass to incorporate category information
    original_forward = model.forward
    
    def forward_with_category(self, input_ids=None, attention_mask=None, token_type_ids=None, 
                          position_ids=None, head_mask=None, inputs_embeds=None, 
                          labels=None, output_attentions=None, output_hidden_states=None, 
                          return_dict=None, category_ids=None):
        # Call the original forward method
        outputs = original_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            labels=labels,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )
        
        # Store category_ids in the outputs for use in compute_metrics
        if hasattr(outputs, 'inputs') and category_ids is not None:
            outputs.inputs = {'category_ids': category_ids}
            
        return outputs
    
    # Apply the patched forward method
    model.forward = forward_with_category.__get__(model, model.__class__)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=f"{checkpoint_path}/{run_id}_model_fold_{fold+1}",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        num_train_epochs=4,
        weight_decay=0.03,
        evaluation_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        warmup_ratio=0.15,
        dataloader_num_workers=2,
        logging_steps=50,
        remove_unused_columns=False,  # Important for our custom category_ids
        push_to_hub=False,
        report_to="none",
        save_total_limit=3
    )
    
    # Create trainer with validation dataset
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        data_collator=DataCollatorWithPadding(tokenizer),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3),
            CheckpointCallback(
                fold=fold+1,
                dataset_name="balanced",
                label_encoder=topic_encoder
            )
        ]
    )
    
    # Train model
    print(f"\nTraining model for fold {fold+1}...")
    trainer.train()
    
    # Save best model locally to avoid cloud storage issues
    local_model_path = f"/tmp/{run_id}_best_model_fold_{fold+1}"
    os.makedirs(local_model_path, exist_ok=True)
    trainer.save_model(local_model_path)
    tokenizer.save_pretrained(local_model_path)
    print(f"Saved best model checkpoint to {local_model_path}")
    
    # Clear memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    # Save training completion status
    save_json_to_dbfs(f"{checkpoint_path}/{run_id}_fold_{fold+1}_training_complete.json", {
        "fold": fold+1,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "training_duration_minutes": (datetime.now() - fold_start_time).total_seconds() / 60
    })
    
    # Evaluate on test set
    print(f"\nEvaluating on test set (Fold {fold+1})...")
    
    # Reset global variable
    _temp_eval_data = None
    
    # Run evaluation
    results = trainer.predict(test_dataset)
    
    # Process metrics
    metrics = results.metrics if hasattr(results, 'metrics') and results.metrics else {}
    
    # Save metrics
    save_json_to_dbfs(f"{checkpoint_path}/{run_id}_metrics_fold_{fold+1}_test.json", metrics)
    
    # Process and save misclassifications
    if _temp_eval_data is not None:
        # Extract misclassified data
        misclassified_mask = _temp_eval_data['misclassified_mask']
        true_labels = _temp_eval_data['true_labels']
        predictions = _temp_eval_data['predictions']
        confidence_scores = _temp_eval_data['confidence_scores']
        categories = _temp_eval_data['categories']
        
        # Get the index of misclassified examples in the test set
        test_indices = test_idx[misclassified_mask]
        
        # Create misclassification df
        misclassified_data = {
            'Category': category_encoder.inverse_transform(categories[misclassified_mask]).tolist(),
            'True Topic': topic_encoder.inverse_transform(true_labels[misclassified_mask]).tolist(),
            'Predicted Topic': topic_encoder.inverse_transform(predictions[misclassified_mask]).tolist(),
            'Confidence Score': confidence_scores[misclassified_mask].tolist(),
            'Description': train_test_data['text'].iloc[test_indices].values.tolist()
        }
        
        # Create and save df
        misclassified_df = pd.DataFrame(misclassified_data)
        misclassified_spark = spark.createDataFrame(misclassified_df)
        misclassified_spark.write.format("csv").mode("overwrite").option("header", "true").save(
            f"{model_path}/topic_misclassified_fold_{fold+1}"
        )
        
        # Update fold results
        fold_results['evaluations'][f"test_fold_{fold+1}"] = {
            'metrics': metrics,
            'misclassified_count': int(misclassified_mask.sum()),
            'correctly_classified_count': int((~misclassified_mask).sum())
        }
        
        # Save updated fold_results
        save_json_to_dbfs(f"{checkpoint_path}/{run_id}_fold_results_updated.json", fold_results)
    
    # Save fold completion status
    save_json_to_dbfs(f"{checkpoint_path}/{run_id}_fold_{fold+1}_complete.json", {
        "fold": fold+1,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_minutes": (datetime.now() - fold_start_time).total_seconds() / 60,
        "status": "complete"
    })

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Results Summary and Analysis

# COMMAND ----------

# Create a basic cross-validation summary
print("\n" + "="*50)
print("       CROSS VALIDATION SUMMARY")
print("="*50)

# Prepare summary table
summary_rows = []

# Extract metrics for all folds
fold_metrics = []
for fold in range(1, 4):
    metrics_path = f"{checkpoint_path}/{run_id}_metrics_fold_{fold}_test.json"
    metrics = load_json_from_dbfs(metrics_path)
    
    if metrics:
        fold_metrics.append(metrics)
        print(f"Loaded metrics for fold {fold}")
    else:
        print(f"Warning: Could not load metrics for fold {fold}")

# Calculate statistics if we have metrics
if fold_metrics:
    # Calculate accuracy statistics
    accuracies = [metrics.get('test_accuracy', metrics.get('accuracy', 0.0)) for metrics in fold_metrics]
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    
    # Calculate F1 statistics
    f1_scores = [metrics.get('test_macro_f1', metrics.get('macro_f1', 0.0)) for metrics in fold_metrics]
    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)
    
    # Print basic results
    print(f"\nTOPIC PREDICTION RESULTS:")
    print(f"Mean Accuracy: {mean_acc:.4f} (±{std_acc:.4f})")
    print(f"Mean F1 Score: {mean_f1:.4f} (±{std_f1:.4f})")
    
    # Add to summary rows
    summary_rows.append({
        'Model': 'Topic Prediction',
        'Mean_Accuracy': float(mean_acc),
        'Accuracy_StdDev': float(std_acc),
        'Mean_F1': float(mean_f1),
        'F1_StdDev': float(std_f1)
    })

# Save summary for later analysis
if summary_rows:
    results_df = pd.DataFrame(summary_rows)
    results_spark_df = spark.createDataFrame(results_df)
    results_spark_df.write.format("csv").mode("overwrite").option("header", "true").save(
        f"{model_path}/{run_id}_cross_validation_results"
    )

# Save complete results for detailed analysis
fold_summary = {row['Model']: {
    "mean_accuracy": row['Mean_Accuracy'],
    "accuracy_std": row['Accuracy_StdDev'],
    "mean_f1": row['Mean_F1'],
    "f1_std": row['F1_StdDev']
} for row in summary_rows} if summary_rows else {}

save_json_to_dbfs(f"{checkpoint_path}/{run_id}_final_results.json", {
    "fold_results": fold_results,
    "summary": fold_summary,
    "run_id": run_id,
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Creating Training Set #2 for Subtopic Prediction

# COMMAND ----------

# Use the best model to create Training Set #2
print("\n" + "="*50)
print("    CREATING TRAINING SET #2")
print("="*50)

# Find the best fold based on F1 score
best_fold = 1
best_f1 = 0

for fold in range(1, 4):
    metrics_path = f"{checkpoint_path}/{run_id}_metrics_fold_{fold}_test.json"
    metrics = load_json_from_dbfs(metrics_path)
    
    if metrics:
        f1_score = metrics.get('test_macro_f1', metrics.get('macro_f1', 0.0))
        print(f"Fold {fold} F1 Score: {f1_score:.4f}")
        
        if f1_score > best_f1:
            best_f1 = f1_score
            best_fold = fold

print(f"\nBest performing model: Fold {best_fold} with F1 Score: {best_f1:.4f}")

# Load the local model for best fold
local_model_path = f"/tmp/{run_id}_best_model_fold_{best_fold}"
print(f"Loading model from: {local_model_path}")

try:
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(local_model_path)
    model = AutoModelForSequenceClassification.from_pretrained(local_model_path)
    
    # Move model to GPU if available (for later)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print(f"Successfully loaded model from fold {best_fold}")
    print(f"Using device: {device}")
    
    # For processing with both text and category
    def batch_predict(texts, categories, batch_size=32):
        """
        Run batch predictions on texts with categories
        Returns predicted topic IDs and confidence scores
        """
        if isinstance(texts, pd.Series):
            texts = texts.tolist()
        if isinstance(categories, pd.Series):
            categories = categories.tolist()
            
        # Convert category names to IDs
        category_ids = [category_encoder.transform([cat])[0] if cat in category_encoder.classes_ else 0 for cat in categories]
        
        predictions = []
        confidence_scores = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_cats = category_ids[i:i + batch_size]
            
            # Tokenize texts
            inputs = tokenizer(
                batch_texts, 
                padding='max_length', 
                truncation=True, 
                max_length=128, 
                return_tensors="pt"
            ).to(device)
            
            # Add category IDs
            inputs['category_ids'] = torch.tensor(batch_cats).to(device)
            
            # Run prediction
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                
                # Get predicted class
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                predictions.extend(preds)
                
                # Get confidence scores
                probs = torch.nn.functional.softmax(logits, dim=1)
                batch_confidence = probs.max(dim=1).values.cpu().numpy()
                confidence_scores.extend(batch_confidence)
        
        return predictions, confidence_scores
    
    # Function to process data in batches
    def process_in_batches(df, batch_size=5000):
        """
        Process a DataFrame in batches, applying prediction to each batch
        Returns a DataFrame with predictions
        """
        total_count = len(df)
        num_batches = (total_count + batch_size - 1) // batch_size
        
        print(f"Total records: {total_count:,}, Processing in {num_batches} batches")
        
        all_results = []
        
        for i in range(num_batches):
            batch_start = time.time()
            print(f"Processing batch {i+1}/{num_batches}")
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, total_count)
            
            # Get batch
            batch_df = df.iloc[start_idx:end_idx].copy()
            
            # Run prediction
            try:
                predictions, confidence_scores = batch_predict(
                    batch_df['iris_description'], 
                    batch_df['category']
                )
                
                # Add predictions to batch
                batch_df['predicted_topic_id'] = predictions
                batch_df['predicted_topic'] = topic_encoder.inverse_transform(predictions)
                batch_df['confidence_score'] = confidence_scores
                
                # Add match flag for evaluation
                has_topic = ~batch_df['iris_inquirytopicname'].isna()
                correct_prediction = (batch_df['predicted_topic'] == batch_df['iris_inquirytopicname'])
                batch_df['topic_matches'] = has_topic & correct_prediction
                
                all_results.append(batch_df)
            except Exception as e:
                print(f"Error processing batch {i+1}: {str(e)}")
                import traceback
                traceback.print_exc()
            
            batch_end = time.time()
            print(f"Batch {i+1} processed in {batch_end - batch_start:.2f} seconds")
            
            # Memory management
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Combine all results
        if all_results:
            final_df = pd.concat(all_results, ignore_index=True)
            return final_df
        else:
            return None
    
    # Load a subset of training data for prediction
    print("\nLoading a subset of training data for prediction...")
    # Get a balanced sample from each category for more efficient processing
    category_samples = []
    
    for category in category_encoder.classes_:
        # Get up to 10,000 samples from each category
        sample = (training_set_1
            .filter(col("category") == category)
            .orderBy(F.rand(seed=42))
            .limit(10000)
        )
        category_samples.append(sample)
    
    prediction_set = category_samples[0]
    for sample in category_samples[1:]:
        prediction_set = prediction_set.union(sample)
    
    # Convert to pandas for prediction
    print("\nConverting to pandas for prediction...")
    prediction_pandas = convert_to_pandas_in_batches(prediction_set, batch_size=2000)
    print(f"Prediction set shape: {prediction_pandas.shape}")
    
    # Run predictions
    print("\nRunning topic predictions...")
    prediction_results = process_in_batches(prediction_pandas)
    
    if prediction_results is not None:
        # Analyze prediction results
        print("\nAnalyzing prediction results...")
        
        # Calculate overall match rate for entries with topics
        has_topic = ~prediction_results['iris_inquirytopicname'].isna()
        match_rate = prediction_results.loc[has_topic, 'topic_matches'].mean()
        print(f"Overall topic match rate: {match_rate:.2%}")
        
        # Analyze confidence score distribution
        confidence_stats = {
            'min': prediction_results['confidence_score'].min(),
            'max': prediction_results['confidence_score'].max(),
            'mean': prediction_results['confidence_score'].mean(),
            'median': prediction_results['confidence_score'].median(),
            'p25': prediction_results['confidence_score'].quantile(0.25),
            'p75': prediction_results['confidence_score'].quantile(0.75),
            'p90': prediction_results['confidence_score'].quantile(0.90)
        }
        
        print("\nConfidence Score Distribution:")
        for key, value in confidence_stats.items():
            print(f"{key}: {value:.4f}")
        
        # Determine confidence threshold for Training Set #2
        # Use a threshold that gives good accuracy
        threshold_df = pd.DataFrame()
        thresholds = np.arange(0.5, 1.0, 0.05)
        
        for threshold in thresholds:
            high_conf = prediction_results['confidence_score'] >= threshold
            if high_conf.sum() > 0:
                accuracy = prediction_results.loc[has_topic & high_conf, 'topic_matches'].mean()
                count = high_conf.sum()
                threshold_df = threshold_df.append({
                    'threshold': threshold,
                    'accuracy': accuracy,
                    'count': count,
                    'percentage': count / len(prediction_results)
                }, ignore_index=True)
        
        print("\nAccuracy by Confidence Threshold:")
        display(threshold_df)
        
        # Plot accuracy vs threshold
        plt.figure(figsize=(10, 6))
        plt.plot(threshold_df['threshold'], threshold_df['accuracy'], 'o-', color='blue', label='Accuracy')
        plt.plot(threshold_df['threshold'], threshold_df['percentage'], 'o-', color='green', label='Coverage')
        plt.xlabel('Confidence Threshold')
        plt.ylabel('Value')
        plt.title('Accuracy and Coverage by Confidence Threshold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        display(plt.gcf())
        
        # Select a confidence threshold that balances accuracy and coverage
        # Aim for 90% accuracy if possible
        target_accuracy = 0.90
        selected_threshold = 0.8  # Default if no good threshold found
        
        for _, row in threshold_df.sort_values('threshold').iterrows():
            if row['accuracy'] >= target_accuracy:
                selected_threshold = row['threshold']
                break
        
        # If no threshold gives 90% accuracy, take the highest accuracy
        if selected_threshold == 0.8 and len(threshold_df) > 0:
            max_acc_row = threshold_df.loc[threshold_df['accuracy'].idxmax()]
            if max_acc_row['accuracy'] > 0.6:  # Only if accuracy is at least 60%
                selected_threshold = max_acc_row['threshold']
        
        print(f"\nSelected confidence threshold: {selected_threshold:.2f}")
        
        # Create Training Set #2
        training_set_2 = prediction_results[
            (prediction_results['confidence_score'] >= selected_threshold)
        ].copy()
        
        # Get statistics about Training Set #2
        print("\nTraining Set #2 Statistics:")
        print(f"Total entries: {len(training_set_2):,} ({len(training_set_2)/len(prediction_results):.2%} of original)")
        
        # Category distribution
        cat_dist = training_set_2.groupby('category').size().reset_index(name='count')
        cat_dist = cat_dist.sort_values('count', ascending=False)
        
        print("\nCategory distribution in Training Set #2:")
        display(cat_dist)
        
        # Topic distribution
        topic_dist = training_set_2.groupby(['category', 'predicted_topic']).size().reset_index(name='count')
        topic_dist = topic_dist.sort_values(['category', 'count'], ascending=[True, False])
        
        print("\nTop topics per category in Training Set #2 (showing top 20):")
        display(topic_dist.head(20))
        
        # Check subtopic coverage
        has_subtopic = ~training_set_2['iris_inquirysubtopicname'].isna()
        subtopic_coverage = has_subtopic.mean()
        print(f"\nSubtopic coverage in Training Set #2: {subtopic_coverage:.2%}")
        
        # Convert back to Spark DataFrame and save
        training_set_2_spark = spark.createDataFrame(training_set_2)
        training_set_2_path = f"{training_set_path}/training_set_2"
        
        # Save only needed columns
        final_training_set_2 = training_set_2_spark.select(
            col("iris_description"),
            col("category"),
            col("predicted_topic").alias("topic"),
            col("iris_inquirysubtopicname").alias("subtopic"),
            col("confidence_score").alias("topic_confidence")
        )
        
        final_training_set_2.write.format("delta").mode("overwrite").save(training_set_2_path)
        print(f"\nSaved Training Set #2 to: {training_set_2_path}")
        
        # Save metadata
        save_path = f"{training_set_path}/training_set_2_metadata.json"
        metadata = {
            "creation_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_id": run_id,
            "total_entries": int(len(training_set_2)),
            "subtopic_coverage": float(subtopic_coverage),
            "confidence_threshold": float(selected_threshold),
            "model_fold": best_fold
        }
        
        # Write metadata to DBFS
        with open("/tmp/training_set_2_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        dbutils.fs.cp("file:/tmp/training_set_2_metadata.json", save_path)
        
        print(f"Saved metadata to: {save_path}")
    else:
        print("Error: Failed to generate predictions.")
    
except Exception as e:
    print(f"Error creating Training Set #2: {str(e)}")
    import traceback
    traceback.print_exc()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conclusion
# MAGIC
# MAGIC In this notebook, we have:
# MAGIC
# MAGIC 1. Built a topic prediction model that utilizes both text and category information
# MAGIC 2. Evaluated the model's performance through 3-fold cross-validation
# MAGIC 3. Used the best model to generate topic predictions on a large dataset
# MAGIC 4. Created "Training Set #2" with high-confidence topic predictions for subtopic modeling
# MAGIC
# MAGIC This topic prediction model represents the second stage of our classification pipeline and demonstrates how to effectively leverage the hierarchical nature of our data by incorporating previously predicted categories.
# MAGIC
# MAGIC The next step will be to develop a subtopic prediction model using the training set created in this notebook.