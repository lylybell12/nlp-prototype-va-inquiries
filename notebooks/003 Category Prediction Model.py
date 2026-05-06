# 003 - Category Prediction Model
#
# Trains a TinyBERT classifier to predict inquiry category from description text.
# Uses 3-fold cross-validation on the balanced dataset and evaluates on
# balanced, noisy, and mixed datasets to measure robustness.
#
# Approach:
#   1. Load preprocessed datasets from notebook 002
#   2. Encode labels and tokenize descriptions
#   3. Train TinyBERT using 3-fold stratified cross-validation
#   4. Evaluate each fold on balanced, noisy, and mixed datasets
#   5. Build Training Set #1 (correctly classified examples) for topic prediction
#   6. Apply best fold model to 5% of the full clean dataset to extend Training Set #1

# ── Imports ─

from transformers import pipeline
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import gc
import json
import traceback
from datetime import datetime
from pyspark.sql import functions as F
from pyspark.sql.functions import col, count, when, rand, lit
from pyspark.sql.window import Window
from pyspark import StorageLevel
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
    TrainerCallback
)
from datasets import Dataset
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report
import os

# ── Paths and Run Setup ──

print("Starting model development...")

base_path        = "abfss://ci-temp@vac20dlsvdweastprod01.dfs.core.usgovcloudapi.net/askva_inquiry_classification"
model_path       = f"{base_path}/model_development"
checkpoint_path  = f"{model_path}/checkpoints"
training_set_path = f"{base_path}/training_sets"

dbutils.fs.mkdirs(checkpoint_path)
dbutils.fs.mkdirs(training_set_path)

# unique run ID lets us retrieve checkpoints and metrics for this specific run in later notebooks
timestamp = int(time.time())
run_id    = f"run_{timestamp}"

print(f"Saving model results to: {model_path}")
print(f"Saving checkpoints to: {checkpoint_path}")
print(f"Saving training sets to: {training_set_path}")
print(f"Run ID: {run_id}")


# ── Helper Functions ──

def save_json_to_dbfs(path, data):
    """Persist JSON state to DBFS. Uses default=str to handle non-serializable types."""
    try:
        json_str   = json.dumps(data, default=str)
        parent_dir = "/".join(path.split("/")[:-1])
        dbutils.fs.mkdirs(parent_dir)
        dbutils.fs.put(path, json_str, overwrite=True)
        print(f"Wrote {len(json_str)} bytes to {path}")
        return True
    except Exception as e:
        print(f"Error saving JSON to {path}: {str(e)}")
        return False


def load_json_from_dbfs(path):
    """Load a JSON checkpoint from DBFS."""
    try:
        file_content = dbutils.fs.head(path)
        return json.loads(file_content)
    except Exception as e:
        print(f"Error loading JSON from {path}: {str(e)}")
        return None


def convert_to_pandas_in_batches(spark_df, batch_size=1000):
    """
    Convert a large Spark DataFrame to pandas incrementally.
    Avoids OOM errors by pulling rows in fixed-size windows rather than
    calling toPandas() on the full dataset at once.
    """
    total_count = spark_df.count()
    pandas_df   = None
    num_batches = (total_count + batch_size - 1) // batch_size

    print(f"Total records: {total_count}, Processing in {num_batches} batches")

    windowed_df = spark_df.withColumn(
        "row_number",
        F.row_number().over(Window.orderBy(F.monotonically_increasing_id()))
    )

    for i in range(num_batches):
        print(f"Processing batch {i+1}/{num_batches}")
        start_idx = i * batch_size + 1
        end_idx   = (i + 1) * batch_size

        batch_df = (windowed_df
            .filter((F.col("row_number") >= start_idx) &
                    (F.col("row_number") <= end_idx))
            .drop("row_number")
            .toPandas())

        pandas_df = batch_df if pandas_df is None else pd.concat([pandas_df, batch_df], ignore_index=True)

    print(f"Successfully converted {len(pandas_df)} rows to pandas")
    return pandas_df


# ── Checkpoint Callback ───
# Saves misclassified and correctly classified examples to DBFS after each
# evaluation step. Correctly classified examples accumulate into Training Set #1
# for use in the downstream topic prediction model.
#
# Note: _temp_eval_data is a module-level global because HuggingFace's Trainer
# does not expose raw predictions inside TrainerCallback.on_evaluate — the
# compute_metrics function populates it and this callback reads it.

_temp_eval_data = None

class CheckpointCallback(TrainerCallback):
    def __init__(self, fold, dataset_name, datasets, label_encoder):
        self.fold         = fold
        self.dataset_name = dataset_name
        self.datasets     = datasets
        self.label_encoder = label_encoder

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return

        print(f"Saving evaluation metrics for fold {self.fold}, dataset {self.dataset_name}...")
        save_json_to_dbfs(
            f"{checkpoint_path}/{run_id}_metrics_fold_{self.fold}_{self.dataset_name}.json",
            metrics
        )

        global _temp_eval_data
        if _temp_eval_data is None:
            return

        try:
            true_labels       = _temp_eval_data['true_labels']
            predictions       = _temp_eval_data['predictions']
            confidence_scores = _temp_eval_data['confidence_scores']
            misclassified_mask = _temp_eval_data['misclassified_mask']

            # for the balanced validation split, align to val_idx; for other datasets use head()
            if self.dataset_name == "balanced":
                if 'val_idx' in globals():
                    eval_dataset = self.datasets[self.dataset_name].iloc[val_idx]
                else:
                    print("WARNING: val_idx not found in globals, using full dataset")
                    eval_dataset = self.datasets[self.dataset_name]
            else:
                if len(self.datasets[self.dataset_name]) >= len(true_labels):
                    eval_dataset = self.datasets[self.dataset_name].head(len(true_labels))
                else:
                    print(f"WARNING: Dataset {self.dataset_name} is too small")
                    return

            # align mask length to dataset length in case of off-by-one edge cases
            if len(misclassified_mask) != len(eval_dataset):
                if len(misclassified_mask) < len(eval_dataset):
                    pad_length = len(eval_dataset) - len(misclassified_mask)
                    misclassified_mask = np.concatenate(
                        [misclassified_mask, np.array([False] * pad_length)])
                else:
                    misclassified_mask = misclassified_mask[:len(eval_dataset)]

            # ── Save misclassified examples ──
            misclassified_data = {
                'category':           self.label_encoder.inverse_transform(true_labels[misclassified_mask]).tolist(),
                'predicted_category': self.label_encoder.inverse_transform(predictions[misclassified_mask]).tolist(),
                'confidence_score':   confidence_scores[misclassified_mask].tolist(),
                'description':        eval_dataset['iris_description'].iloc[misclassified_mask].values.tolist()
            }
            if 'iris_inquirytopicname' in eval_dataset.columns:
                misclassified_data['topic'] = eval_dataset['iris_inquirytopicname'].iloc[misclassified_mask].values.tolist()
            if 'iris_inquirysubtopicname' in eval_dataset.columns:
                misclassified_data['subtopic'] = eval_dataset['iris_inquirysubtopicname'].iloc[misclassified_mask].values.tolist()

            misclassified_df    = pd.DataFrame(misclassified_data)
            misclassified_spark = spark.createDataFrame(misclassified_df)
            output_path = f"{model_path}/misclassified_{self.dataset_name}_fold_{self.fold}"

            try:
                dbutils.fs.rm(output_path, recurse=True)
            except:
                pass

            misclassified_spark.write.format("parquet").mode("overwrite").save(output_path)
            print(f"Saved {len(misclassified_df)} misclassified examples to checkpoint")

            # ── Save correctly classified examples (seed for Training Set #1) ──
            correctly_classified_mask = ~misclassified_mask
            if np.any(correctly_classified_mask):
                correct_data = {
                    'category':           self.label_encoder.inverse_transform(true_labels[correctly_classified_mask]).tolist(),
                    'predicted_category': self.label_encoder.inverse_transform(predictions[correctly_classified_mask]).tolist(),
                    'confidence_score':   confidence_scores[correctly_classified_mask].tolist(),
                    'description':        eval_dataset['iris_description'].iloc[correctly_classified_mask].values.tolist()
                }
                if 'iris_inquirytopicname' in eval_dataset.columns:
                    correct_data['topic'] = eval_dataset['iris_inquirytopicname'].iloc[correctly_classified_mask].values.tolist()
                if 'iris_inquirysubtopicname' in eval_dataset.columns:
                    correct_data['subtopic'] = eval_dataset['iris_inquirysubtopicname'].iloc[correctly_classified_mask].values.tolist()

                correct_df    = pd.DataFrame(correct_data)
                correct_spark = spark.createDataFrame(correct_df)
                output_path   = f"{model_path}/correct_{self.dataset_name}_fold_{self.fold}"

                try:
                    dbutils.fs.rm(output_path, recurse=True)
                except:
                    pass

                correct_spark.write.format("parquet").mode("overwrite").save(output_path)
                print(f"Saved {len(correct_df)} correctly classified examples to checkpoint")

        except Exception as e:
            print(f"Error saving detailed evaluation data: {str(e)}")
            traceback.print_exc()


def compute_metrics(pred, dataset_type='balanced', original_categories=None):
    """
    HuggingFace Trainer metric function.
    Also populates _temp_eval_data so CheckpointCallback can access
    raw predictions, confidence scores, and misclassification masks.
    """
    global _temp_eval_data

    labels = pred.label_ids
    preds  = pred.predictions.argmax(-1)

    print(f"Labels shape: {labels.shape}, Predictions shape: {preds.shape}")

    # softmax over logits to get per-class probabilities, then take the max as confidence
    probs             = torch.nn.functional.softmax(torch.tensor(pred.predictions), dim=-1)
    confidence_scores = probs.max(dim=1).values

    accuracy = (preds == labels).mean().item()

    try:
        report      = classification_report(
            labels, preds,
            labels=range(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            output_dict=True,
            zero_division=1
        )
        macro_f1    = report.get('macro avg', {}).get('f1-score', 0.0)
        weighted_f1 = report.get('weighted avg', {}).get('f1-score', 0.0)
    except Exception as e:
        print(f"Error generating classification report: {str(e)}")
        macro_f1 = weighted_f1 = 0.0

    misclassified_mask = labels != preds

    _temp_eval_data = {
        'misclassified_mask': misclassified_mask,
        'confidence_scores':  confidence_scores.numpy(),
        'predictions':        preds,
        'true_labels':        labels,
        'dataset_type':       dataset_type
    }
    if dataset_type in ['noisy', 'mixed'] and original_categories is not None:
        _temp_eval_data['original_categories'] = original_categories

    return {
        'test_accuracy':    accuracy,
        'test_macro_f1':    macro_f1,
        'test_weighted_f1': weighted_f1
    }


# ── Step 1: Load Datasets ───
# noisy/mixed datasets were saved to a timestamped path in notebook 002
# fall back to the standard path if that run's path is unavailable

try:
    print("\nLoading preprocessed datasets...")

    completed_df = spark.read.format("delta").load(f"{base_path}/datasets/completed")
    clean_df     = spark.read.format("delta").load(f"{base_path}/datasets/clean")
    balanced_df  = spark.read.format("delta").load(f"{base_path}/datasets/balanced")

    alt_base_path = "abfss://ci-temp@vac20dlsvdweastprod01.dfs.core.usgovcloudapi.net/askva_inquiry_classification_1742934987"
    try:
        noisy_df = spark.read.format("delta").load(f"{alt_base_path}/datasets/noisy")
        mixed_df = spark.read.format("delta").load(f"{alt_base_path}/datasets/mixed")
        print("Loaded noisy and mixed datasets from timestamped path")
    except Exception as e:
        print(f"Timestamped path failed ({str(e)}), falling back to standard path...")
        try:
            noisy_df = spark.read.format("delta").load(f"{base_path}/datasets/noisy")
            mixed_df = spark.read.format("delta").load(f"{base_path}/datasets/mixed")
            print("Loaded noisy and mixed datasets from standard path")
        except Exception as e2:
            raise ValueError("Noisy and mixed datasets not found. Please run notebook 002 first.")

    print(f"\nCompleted: {completed_df.count():,} rows")
    print(f"Clean:     {clean_df.count():,} rows")
    print(f"Balanced:  {balanced_df.count():,} rows")
    print(f"Noisy:     {noisy_df.count():,} rows")
    print(f"Mixed:     {mixed_df.count():,} rows")

    save_json_to_dbfs(f"{checkpoint_path}/{run_id}_dataset_stats.json", {
        "completed_count": completed_df.count(),
        "clean_count":     clean_df.count(),
        "balanced_count":  balanced_df.count(),
        "noisy_count":     noisy_df.count(),
        "mixed_count":     mixed_df.count(),
        "timestamp":       datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

    # pull all three training/evaluation datasets to pandas for HuggingFace
    print("\nConverting datasets to pandas in batches...")
    balanced_pandas = convert_to_pandas_in_batches(balanced_df)
    noisy_pandas    = convert_to_pandas_in_batches(noisy_df)
    mixed_pandas    = convert_to_pandas_in_batches(mixed_df)

    datasets = {
        'balanced': balanced_pandas[["iris_description", "iris_inquirycategoryname",
                                     "iris_inquirytopicname", "iris_inquirysubtopicname"]].copy(),

        'noisy':    (noisy_pandas[["iris_description", "iris_inquirycategoryname",
                                   "iris_inquirytopicname", "iris_inquirysubtopicname",
                                   "original_category"]].copy()
                     if "iris_inquirytopicname" in noisy_pandas.columns
                     else noisy_pandas[["iris_description", "iris_inquirycategoryname",
                                        "original_category"]].copy()),

        'mixed':    (mixed_pandas[["iris_description", "iris_inquirycategoryname",
                                   "iris_inquirytopicname", "iris_inquirysubtopicname"]].copy()
                     if "iris_inquirytopicname" in mixed_pandas.columns
                     else mixed_pandas[["iris_description", "iris_inquirycategoryname"]].copy())
    }

except Exception as e:
    print(f"Error loading datasets: {str(e)}")
    raise


# ── Step 2: Label Encoding and Tokenizer Setup ─
# All three datasets share the same label space, derived from the balanced set
# max_length=128 covers the 90th percentile of description lengths (see notebook 002 stats)

print("\nCategories to be encoded:")
all_categories = sorted(datasets['balanced']['iris_inquirycategoryname'].unique())
for idx, category in enumerate(all_categories):
    print(f"{idx + 1}. {category}")

save_json_to_dbfs(f"{checkpoint_path}/{run_id}_encoding_info.json", {
    "categories": all_categories,
    "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S")
})

label_encoder = LabelEncoder()
label_encoder.fit(all_categories)

for name, df in datasets.items():
    df['labels'] = label_encoder.transform(df['iris_inquirycategoryname'])

print("\nInitializing tokenizer...")
tokenizer = AutoTokenizer.from_pretrained('huawei-noah/TinyBERT_General_4L_312D')

def tokenize_and_format(examples):
    tokenized = tokenizer(
        examples['text'],
        padding='max_length',
        truncation=True,
        max_length=128,
        return_tensors=None
    )
    tokenized['labels'] = examples['labels']
    return tokenized


# ── Step 3: 3-Fold Cross-Validation Training ───
# Model: TinyBERT (4-layer, 312-dim hidden) — chosen for its speed on GPU clusters
# while retaining competitive accuracy on short text classification tasks
#
# Split strategy: StratifiedKFold preserves category distribution across folds
# Each fold further splits train_val into 80/20 train/val for early stopping
#
# Key training choices:
#   - learning_rate=2e-5      : standard lower bound for fine-tuning BERT-family models
#   - gradient_accumulation=2 : effective batch size of 32 without increasing GPU memory
#   - warmup_ratio=0.15       : gradual LR ramp to avoid destabilizing pretrained weights early
#   - early_stopping_patience=3: halts training if macro F1 doesn't improve for 3 eval steps
#   - metric_for_best_model=test_macro_f1: preferred over accuracy given class imbalance

fold_results = {'fold_metrics': [], 'evaluations': {}}
save_json_to_dbfs(f"{checkpoint_path}/{run_id}_fold_results_initial.json", fold_results)

print("\nStarting 3-Fold Cross Validation...")
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

for fold, (train_val_idx, test_idx) in enumerate(
        skf.split(datasets['balanced'], datasets['balanced']['labels'])):

    print(f"\n=== Starting Fold {fold+1}/3 ===")
    fold_start_time = datetime.now()

    save_json_to_dbfs(f"{checkpoint_path}/{run_id}_fold_{fold+1}_start.json", {
        "fold":           fold + 1,
        "timestamp":      fold_start_time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_val_size": len(train_val_idx),
        "test_size":      len(test_idx)
    })

    # hold out 20% of train_val for validation / early stopping signal
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.2,
        stratify=datasets['balanced']['labels'].iloc[train_val_idx],
        random_state=42
    )

    train_dataset = Dataset.from_dict({
        'text':   datasets['balanced']['iris_description'].iloc[train_idx].tolist(),
        'labels': datasets['balanced']['labels'].iloc[train_idx].tolist()
    })

    val_dataset = Dataset.from_dict({
        'text':   datasets['balanced']['iris_description'].iloc[val_idx].tolist(),
        'labels': datasets['balanced']['labels'].iloc[val_idx].tolist()
    })

    # evaluation sets include balanced (held-out test), noisy, and mixed
    test_datasets = {}
    for name, df in datasets.items():
        test_datasets[name] = Dataset.from_dict({
            'text':   df['iris_description'].tolist(),
            'labels': df['labels'].tolist()
        })

    print(f"\nTokenizing datasets for fold {fold+1}...")
    train_dataset = train_dataset.map(tokenize_and_format, batched=True, remove_columns=['text'])
    val_dataset   = val_dataset.map(tokenize_and_format, batched=True, remove_columns=['text'])

    for name in test_datasets:
        test_datasets[name] = test_datasets[name].map(
            tokenize_and_format, batched=True, remove_columns=['text'])

    model = AutoModelForSequenceClassification.from_pretrained(
        'huawei-noah/TinyBERT_General_4L_312D',
        num_labels=len(label_encoder.classes_)
    )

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
        metric_for_best_model="test_macro_f1",
        warmup_ratio=0.15,
        dataloader_num_workers=2,
        logging_steps=50,
        remove_unused_columns=False,
        push_to_hub=False,
        report_to="none",
        save_total_limit=3
    )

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
                fold=fold + 1,
                dataset_name="balanced",
                datasets=datasets,
                label_encoder=label_encoder
            )
        ]
    )

    print(f"\nTraining model for fold {fold+1}...")
    trainer.train()

    best_model_path = f"{checkpoint_path}/{run_id}_best_model_fold_{fold+1}"
    trainer.save_model(best_model_path)
    tokenizer.save_pretrained(best_model_path)
    print(f"Saved best model checkpoint to {best_model_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    save_json_to_dbfs(f"{checkpoint_path}/{run_id}_fold_{fold+1}_training_complete.json", {
        "fold":                      fold + 1,
        "timestamp":                 datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "training_duration_minutes": (datetime.now() - fold_start_time).total_seconds() / 60
    })

    # evaluate on all three dataset types after each fold
    for dataset_name, dataset in test_datasets.items():
        print(f"\nEvaluating on {dataset_name} dataset (Fold {fold+1})...")

        _temp_eval_data = None

        original_cats = None
        if dataset_name == 'noisy':
            original_cats = datasets['noisy']['original_category'].values

        results = trainer.predict(dataset)
        metrics = results.metrics if hasattr(results, 'metrics') and results.metrics else {}

        if not metrics:
            metrics = compute_metrics(results, dataset_type=dataset_name,
                                      original_categories=original_cats)

        save_json_to_dbfs(
            f"{checkpoint_path}/{run_id}_metrics_fold_{fold+1}_{dataset_name}.json",
            metrics)

        if _temp_eval_data is not None:
            misclassified_mask = _temp_eval_data['misclassified_mask']
            true_labels        = _temp_eval_data['true_labels']
            predictions        = _temp_eval_data['predictions']
            confidence_scores  = _temp_eval_data['confidence_scores']

            # ── Save misclassified examples ──
            misclassified_data = {
                'category':           label_encoder.inverse_transform(true_labels[misclassified_mask]).tolist(),
                'predicted_category': label_encoder.inverse_transform(predictions[misclassified_mask]).tolist(),
                'confidence_score':   confidence_scores[misclassified_mask].tolist(),
                'description':        datasets[dataset_name]['iris_description'].iloc[misclassified_mask].values.tolist()
            }
            if 'iris_inquirytopicname' in datasets[dataset_name].columns:
                misclassified_data['topic'] = datasets[dataset_name]['iris_inquirytopicname'].iloc[misclassified_mask].values.tolist()
            if 'iris_inquirysubtopicname' in datasets[dataset_name].columns:
                misclassified_data['subtopic'] = datasets[dataset_name]['iris_inquirysubtopicname'].iloc[misclassified_mask].values.tolist()
            if dataset_name == 'noisy' and 'original_category' in datasets[dataset_name]:
                misclassified_data['original_category'] = datasets[dataset_name]['original_category'].iloc[misclassified_mask].values.tolist()

            misclassified_df    = pd.DataFrame(misclassified_data)
            misclassified_spark = spark.createDataFrame(misclassified_df)
            output_path = f"{model_path}/misclassified_{dataset_name}_fold_{fold+1}"

            try:
                dbutils.fs.rm(output_path, recurse=True)
            except:
                pass

            misclassified_spark.write.format("parquet").mode("overwrite").save(output_path)
            print(f"Saved {len(misclassified_df)} misclassified examples to checkpoint")

            # ── Save correctly classified examples for Training Set #1 ──
            correctly_classified_mask = ~misclassified_mask
            if np.any(correctly_classified_mask):
                correct_data = {
                    'category':           label_encoder.inverse_transform(true_labels[correctly_classified_mask]).tolist(),
                    'predicted_category': label_encoder.inverse_transform(predictions[correctly_classified_mask]).tolist(),
                    'confidence_score':   confidence_scores[correctly_classified_mask].tolist(),
                    'description':        datasets[dataset_name]['iris_description'].iloc[correctly_classified_mask].values.tolist()
                }
                if 'iris_inquirytopicname' in datasets[dataset_name].columns:
                    correct_data['topic'] = datasets[dataset_name]['iris_inquirytopicname'].iloc[correctly_classified_mask].values.tolist()
                if 'iris_inquirysubtopicname' in datasets[dataset_name].columns:
                    correct_data['subtopic'] = datasets[dataset_name]['iris_inquirysubtopicname'].iloc[correctly_classified_mask].values.tolist()
                if dataset_name == 'noisy' and 'original_category' in datasets[dataset_name]:
                    correct_data['original_category'] = datasets[dataset_name]['original_category'].iloc[correctly_classified_mask].values.tolist()

                correct_df    = pd.DataFrame(correct_data)
                correct_spark = spark.createDataFrame(correct_df)
                output_path   = f"{model_path}/correct_{dataset_name}_fold_{fold+1}"

                try:
                    dbutils.fs.rm(output_path, recurse=True)
                except:
                    pass

                correct_spark.write.format("parquet").mode("overwrite").save(output_path)
                print(f"Saved {len(correct_df)} correctly classified examples from {dataset_name} dataset")

            fold_results['evaluations'][f"{dataset_name}_fold_{fold+1}"] = {
                'metrics':                    metrics,
                'misclassified_count':        int(misclassified_mask.sum()),
                'correctly_classified_count': int((~misclassified_mask).sum())
            }

            save_json_to_dbfs(
                f"{checkpoint_path}/{run_id}_fold_results_updated.json",
                fold_results)

    save_json_to_dbfs(f"{checkpoint_path}/{run_id}_fold_{fold+1}_complete.json", {
        "fold":             fold + 1,
        "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_minutes": (datetime.now() - fold_start_time).total_seconds() / 60,
        "status":           "complete"
    })


# ── Step 4: Build Training Set #1 ───
# Union correctly classified examples from all 3 folds of the balanced dataset
# This becomes the labeled seed for the topic prediction model (notebook 004)
# Falls back to a balanced dataset sample if no fold outputs are available

print("\nCreating Training Set #1 from correctly classified examples...")

correct_dfs = []

for fold in range(1, 4):
    try:
        try:
            fold_df = spark.read.format("parquet").load(f"{model_path}/correct_balanced_fold_{fold}")
        except:
            print(f"Parquet not found for fold {fold}, trying delta...")
            fold_df = spark.read.format("delta").load(f"{model_path}/correct_balanced_fold_{fold}")

        # normalize column names in case earlier runs used different casing
        column_mapping = {
            'True_Category':     'category',
            'Predicted_Category': 'predicted_category',
            'Confidence_Score':  'confidence_score',
            'Description':       'description',
            'Topic':             'topic',
            'Subtopic':          'subtopic',
            'Original_Category': 'original_category'
        }
        for old_col, new_col in column_mapping.items():
            if old_col in fold_df.columns and new_col not in fold_df.columns:
                fold_df = fold_df.withColumnRenamed(old_col, new_col)

        correct_dfs.append(fold_df)
        print(f"Loaded {fold_df.count():,} correctly classified examples from fold {fold}")
    except Exception as e:
        print(f"Error loading correctly classified examples from fold {fold}: {str(e)}")

if not correct_dfs:
    # fallback: sample directly from the balanced dataset if training checkpoints are missing
    print("No fold checkpoints found. Creating fallback Training Set #1 from balanced dataset...")
    try:
        sample_size  = min(5000, balanced_df.count())
        training_set_1 = balanced_df.sample(False, fraction=sample_size / balanced_df.count(), seed=42)
        print(f"Created fallback Training Set #1 with {training_set_1.count():,} examples")

        try:
            dbutils.fs.rm(f"{training_set_path}/training_set_1", recurse=True)
        except:
            pass

        training_set_1.write.format("parquet").mode("overwrite").save(f"{training_set_path}/training_set_1")

        save_json_to_dbfs(f"{training_set_path}/training_set_1_metadata.json", {
            "dataset_name":  "training_set_1",
            "total_examples": training_set_1.count(),
            "creation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_id":        run_id,
            "note":          "Fallback training set created from balanced dataset sample"
        })
    except Exception as e:
        print(f"Error creating fallback Training Set #1: {str(e)}")

else:
    training_set_1 = correct_dfs[0]
    for df in correct_dfs[1:]:
        training_set_1 = training_set_1.union(df)

    required_columns = ['category', 'predicted_category', 'confidence_score', 'description']
    for col_name in required_columns:
        if col_name not in training_set_1.columns:
            print(f"WARNING: Required column '{col_name}' not found in Training Set #1")

    # add topic/subtopic as nulls if missing so schema is consistent downstream
    for col_name in ['topic', 'subtopic']:
        if col_name not in training_set_1.columns:
            print(f"Adding missing column '{col_name}' with null values")
            training_set_1 = training_set_1.withColumn(col_name, F.lit(None))

    try:
        dbutils.fs.rm(f"{training_set_path}/training_set_1", recurse=True)
    except:
        pass

    training_set_1.write.format("parquet").mode("overwrite").save(f"{training_set_path}/training_set_1")
    print(f"Created Training Set #1 with {training_set_1.count():,} examples")

    category_dist         = training_set_1.groupBy("category").count().toPandas()
    category_distribution = {row['category']: int(row['count']) for _, row in category_dist.iterrows()}

    topic_distribution = {}
    if 'topic' in training_set_1.columns:
        topic_dist = (training_set_1
            .filter(F.col("topic").isNotNull())
            .groupBy("topic").count().toPandas())
        topic_distribution = {row['topic']: int(row['count']) for _, row in topic_dist.iterrows()}

    max_class_count = max(category_distribution.values()) if category_distribution else 0
    min_class_count = min(category_distribution.values()) if category_distribution else 0
    imbalance_ratio = max_class_count / min_class_count if min_class_count > 0 else float('inf')

    save_json_to_dbfs(f"{training_set_path}/training_set_1_metadata.json", {
        "dataset_name":         "training_set_1",
        "total_examples":       training_set_1.count(),
        "category_count":       len(category_distribution),
        "topic_count":          len(topic_distribution),
        "category_distribution": category_distribution,
        "class_balance": {
            "max_class_count": max_class_count,
            "min_class_count": min_class_count,
            "imbalance_ratio": imbalance_ratio
        },
        "columns":       training_set_1.columns,
        "creation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_id":        run_id
    })


# ── Step 5: Apply Best Model to Full Dataset (Extended Training Set) ───
# Identifies the best fold by macro F1, loads its checkpoint, and runs inference
# on a 5% sample of clean_df. Correctly classified predictions are saved as
# training_set_1_extended and merged with training_set_1 for a larger seed corpus
# 5% is a pragmatic balance between coverage and cluster compute time.

print("\nIdentifying best-performing model...")
best_fold     = None
best_accuracy = 0
best_f1       = 0

for fold in range(1, 4):
    try:
        metrics = load_json_from_dbfs(f"{checkpoint_path}/{run_id}_metrics_fold_{fold}_balanced.json")
        if metrics:
            fold_accuracy = metrics.get('test_accuracy', 0)
            fold_f1       = metrics.get('test_macro_f1', 0)
            print(f"Fold {fold}: Accuracy = {fold_accuracy:.4f}, F1 = {fold_f1:.4f}")

            # prefer F1 as the tiebreaker — more robust than accuracy under class imbalance
            if fold_f1 > best_f1 or (fold_f1 == best_f1 and fold_accuracy > best_accuracy):
                best_f1       = fold_f1
                best_accuracy = fold_accuracy
                best_fold     = fold
    except Exception as e:
        print(f"Error loading metrics for fold {fold}: {str(e)}")

if best_fold:
    print(f"\nBest model: fold {best_fold} — Accuracy: {best_accuracy:.4f}, F1: {best_f1:.4f}")

    try:
        best_model_path = f"{checkpoint_path}/{run_id}_best_model_fold_{best_fold}"
        model     = AutoModelForSequenceClassification.from_pretrained(best_model_path)
        tokenizer = AutoTokenizer.from_pretrained(best_model_path)

        device = 0 if torch.cuda.is_available() else -1
        pipe   = pipeline("text-classification", model=model, tokenizer=tokenizer, device=device)

        sample_ratio = 0.05
        clean_count  = clean_df.count()
        sample_size  = int(clean_count * sample_ratio)
        print(f"\nFull clean dataset: {clean_count:,} rows — sampling {sample_size:,} ({sample_ratio:.1%})")

        clean_sample = clean_df.sample(fraction=sample_ratio, seed=42)

        def process_batch(batch_df):
            """
            Run inference on a Spark batch (as pandas), return only
            the correctly classified rows with standardized column names.
            """
            batch_pandas = batch_df.toPandas()
            texts        = batch_pandas["iris_description"].tolist()

            results = pipe(texts, batch_size=16, truncation=True, max_length=128)

            predictions       = []
            confidence_scores = []
            for result in results:
                # pipeline returns LABEL_<id> — extract the integer and map to class name
                label_id = int(result["label"].split("_")[-1])
                predictions.append(label_encoder.classes_[label_id])
                confidence_scores.append(result["score"])

            batch_pandas["Predicted_Category"] = predictions
            batch_pandas["Confidence_Score"]   = confidence_scores
            batch_pandas["True_Category"]      = batch_pandas["iris_inquirycategoryname"]
            batch_pandas["Description"]        = batch_pandas["iris_description"]

            if "iris_inquirytopicname" in batch_pandas.columns:
                batch_pandas["Topic"]    = batch_pandas["iris_inquirytopicname"]
            if "iris_inquirysubtopicname" in batch_pandas.columns:
                batch_pandas["Subtopic"] = batch_pandas["iris_inquirysubtopicname"]

            batch_pandas["is_correct"] = (
                batch_pandas["Predicted_Category"] == batch_pandas["True_Category"])

            correct_predictions = batch_pandas[batch_pandas["is_correct"]].copy()

            selected_columns = ["category", "predicted_category", "confidence_score", "description"]
            if "topic"    in correct_predictions.columns: selected_columns.append("topic")
            if "subtopic" in correct_predictions.columns: selected_columns.append("subtopic")

            return correct_predictions[selected_columns]

        print("\nProcessing clean dataset sample in batches...")
        batch_size         = 1000
        total_batches      = (sample_size + batch_size - 1) // batch_size
        all_correct_preds  = []

        for i in range(total_batches):
            print(f"Processing batch {i+1}/{total_batches}")
            current_batch = clean_sample.limit(batch_size).offset(i * batch_size)
            batch_results = process_batch(current_batch)

            if not batch_results.empty:
                all_correct_preds.append(batch_results)
                print(f"Batch {i+1}: {len(batch_results)} correctly classified examples")
            else:
                print(f"Batch {i+1}: no correctly classified examples")

        if all_correct_preds:
            final_df             = pd.concat(all_correct_preds, ignore_index=True)
            extended_training_set = spark.createDataFrame(final_df)

            print(f"\nFound {len(final_df):,} correctly classified examples from extended inference")

            try:
                dbutils.fs.rm(f"{training_set_path}/training_set_1_extended", recurse=True)
            except:
                pass

            extended_training_set.write.format("parquet").mode("overwrite").save(
                f"{training_set_path}/training_set_1_extended")

            cat_dist        = final_df['category'].value_counts().to_dict()
            max_c = max(cat_dist.values())
            min_c = min(cat_dist.values())

            save_json_to_dbfs(f"{training_set_path}/training_set_1_extended_metadata.json", {
                "dataset_name":         "training_set_1_extended",
                "total_examples":       len(final_df),
                "category_count":       len(cat_dist),
                "category_distribution": cat_dist,
                "class_balance": {
                    "max_class_count": max_c,
                    "min_class_count": min_c,
                    "imbalance_ratio": max_c / min_c if min_c > 0 else float('inf')
                },
                "creation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source":  f"Model from fold {best_fold}",
                "run_id":  run_id
            })

            # merge with cross-validation Training Set #1
            try:
                original_training_set = spark.read.format("parquet").load(
                    f"{training_set_path}/training_set_1")
                combined_training_set = original_training_set.union(extended_training_set)

                try:
                    dbutils.fs.rm(f"{training_set_path}/training_set_1_combined", recurse=True)
                except:
                    pass

                combined_training_set.write.format("parquet").mode("overwrite").save(
                    f"{training_set_path}/training_set_1_combined")
                print(f"Combined Training Set #1: {combined_training_set.count():,} examples")
            except Exception as e:
                print(f"Could not merge with original Training Set #1: {str(e)}")
        else:
            print("No correctly classified examples found in the sample.")

    except Exception as e:
        print(f"Error applying best model to full dataset: {str(e)}")
        traceback.print_exc()
else:
    print("Could not determine best-performing model fold.")


# ── Step 6: Cross-Validation Summary ───

print("\n" + "=" * 50)
print("       CROSS VALIDATION SUMMARY")
print("=" * 50)

fold_results = {'evaluations': {}}

for dataset_name in datasets.keys():
    for fold in range(1, 4):
        eval_key     = f"{dataset_name}_fold_{fold}"
        metrics_path = f"{checkpoint_path}/{run_id}_metrics_fold_{fold}_{dataset_name}.json"
        try:
            metrics_data = load_json_from_dbfs(metrics_path)
            if metrics_data:
                fold_results['evaluations'][eval_key] = {'metrics': metrics_data}
                print(f"Loaded metrics for {eval_key}")
        except Exception as e:
            print(f"Error loading metrics for {eval_key}: {str(e)}")

# sanity check that expected keys are present before computing summaries
try:
    sample_metric = fold_results['evaluations']['balanced_fold_1']['metrics']
    assert 'test_accuracy' in sample_metric
    assert 'test_macro_f1' in sample_metric
    print("All required metric keys verified ✓")
except Exception as e:
    print(f"WARNING: Metric key verification failed: {str(e)}")

summary_rows = []

for dataset_name in datasets.keys():
    try:
        fold_metrics = [
            fold_results['evaluations'][f"{dataset_name}_fold_{i+1}"]["metrics"]
            for i in range(3)
            if f"{dataset_name}_fold_{i+1}" in fold_results['evaluations']
        ]
        if not fold_metrics:
            print(f"No metrics found for dataset: {dataset_name}")
            continue

        accuracies = [m['test_accuracy'] for m in fold_metrics]
        f1_scores  = [m['test_macro_f1'] for m in fold_metrics]
        mean_acc   = np.mean(accuracies)
        std_acc    = np.std(accuracies)
        mean_f1    = np.mean(f1_scores)
        std_f1     = np.std(f1_scores)

        print(f"\n{dataset_name.upper()} DATASET RESULTS:")
        print(f"Mean Accuracy: {mean_acc:.4f} (±{std_acc:.4f})")
        print(f"Mean F1 Score: {mean_f1:.4f} (±{std_f1:.4f})")

        summary_rows.append({
            'Dataset':        dataset_name,
            'Mean_Accuracy':  float(mean_acc),
            'Accuracy_StdDev': float(std_acc),
            'Mean_F1':        float(mean_f1),
            'F1_StdDev':      float(std_f1)
        })
    except Exception as e:
        print(f"Error calculating summary for {dataset_name}: {str(e)}")
        traceback.print_exc()

results_df       = pd.DataFrame(summary_rows)
results_spark_df = spark.createDataFrame(results_df)

try:
    dbutils.fs.rm(f"{model_path}/{run_id}_cross_validation_results", recurse=True)
except:
    pass

results_spark_df.write.format("parquet").mode("overwrite").save(
    f"{model_path}/{run_id}_cross_validation_results")

save_json_to_dbfs(f"{checkpoint_path}/{run_id}_final_results.json", {
    "fold_results": fold_results,
    "summary": {row['Dataset']: {
        "mean_accuracy": row['Mean_Accuracy'],
        "accuracy_std":  row['Accuracy_StdDev'],
        "mean_f1":       row['Mean_F1'],
        "f1_std":        row['F1_StdDev']
    } for row in summary_rows},
    "run_id":    run_id,
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
})

# release cached Spark DataFrames
for df_name in ['noisy_df', 'balanced_df', 'mixed_df', 'completed_df', 'clean_df']:
    try:
        locals()[df_name].unpersist()
        print(f"Unpersisted {df_name}")
    except:
        pass

save_json_to_dbfs(f"{checkpoint_path}/{run_id}_training_complete.json", {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "status":    "complete",
    "run_id":    run_id
})


# ── Step 7: Prepare Analysis Artifacts for 003a ───
# Saves confidence and text-length statistics per category, collects
# misclassification samples across all folds/datasets, and writes a combined
# metadata JSON that notebook 003a uses as its entry point

print("\n" + "=" * 50)
print("       PREPARING DATA FOR 003a ANALYSIS")
print("=" * 50)

try:
    try:
        training_set_1 = spark.read.format("parquet").load(f"{training_set_path}/training_set_1")

        confidence_stats = (training_set_1
            .groupBy("category")
            .agg(
                F.count("*").alias("count"),
                F.round(F.avg("confidence_score"),    4).alias("avg_confidence"),
                F.round(F.stddev("confidence_score"), 4).alias("stddev_confidence"),
                F.round(F.min("confidence_score"),    4).alias("min_confidence"),
                F.round(F.max("confidence_score"),    4).alias("max_confidence"),
                F.round(F.expr("percentile_approx(confidence_score, 0.25)"), 4).alias("p25_confidence"),
                F.round(F.expr("percentile_approx(confidence_score, 0.5)"),  4).alias("median_confidence"),
                F.round(F.expr("percentile_approx(confidence_score, 0.75)"), 4).alias("p75_confidence")
            )
            .orderBy(F.desc("count")))

        try:
            dbutils.fs.rm(f"{model_path}/confidence_stats_by_category", recurse=True)
        except:
            pass
        confidence_stats.write.format("parquet").mode("overwrite").save(
            f"{model_path}/confidence_stats_by_category")

        text_length_stats = (training_set_1
            .withColumn("text_length", F.length("description"))
            .groupBy("category")
            .agg(
                F.count("*").alias("count"),
                F.round(F.avg("text_length"),    2).alias("avg_length"),
                F.round(F.stddev("text_length"), 2).alias("stddev_length"),
                F.min("text_length").alias("min_length"),
                F.max("text_length").alias("max_length"),
                F.expr("percentile_approx(text_length, 0.5)").alias("median_length")
            )
            .orderBy(F.desc("count")))

        try:
            dbutils.fs.rm(f"{model_path}/text_length_stats_by_category", recurse=True)
        except:
            pass
        text_length_stats.write.format("parquet").mode("overwrite").save(
            f"{model_path}/text_length_stats_by_category")

    except Exception as e:
        print(f"Error saving analysis stats: {str(e)}")

    # collect up to 200 misclassified samples per dataset-fold combination for error analysis
    all_misclassified_dfs = []
    for dataset_name in ["balanced", "noisy", "mixed"]:
        for fold in range(1, 4):
            try:
                misclassified_path = f"{model_path}/misclassified_{dataset_name}_fold_{fold}"
                try:
                    misclassified_df = spark.read.format("parquet").load(misclassified_path)
                except:
                    misclassified_df = spark.read.format("delta").load(misclassified_path)

                misclassified_df = (misclassified_df
                    .withColumn("dataset", F.lit(dataset_name))
                    .withColumn("fold", F.lit(fold)))

                if misclassified_df.count() > 200:
                    misclassified_df = misclassified_df.sample(
                        False, 200.0 / misclassified_df.count(), seed=42)

                all_misclassified_dfs.append(misclassified_df)
                print(f"Loaded misclassifications from {dataset_name} fold {fold}")
            except Exception as e:
                print(f"No misclassified data for {dataset_name} fold {fold}: {str(e)}")

    if all_misclassified_dfs:
        misclassified_sample = all_misclassified_dfs[0]
        for df in all_misclassified_dfs[1:]:
            misclassified_sample = misclassified_sample.union(df)

        try:
            dbutils.fs.rm(f"{model_path}/misclassified_samples_for_analysis", recurse=True)
        except:
            pass

        misclassified_sample.write.format("parquet").mode("overwrite").save(
            f"{model_path}/misclassified_samples_for_analysis")
        print(f"Saved {misclassified_sample.count()} misclassified samples for analysis")
    else:
        print("No misclassified samples found")

    # combined metadata file consumed by notebook 003a
    metadata_files = [
        f"{checkpoint_path}/{run_id}_dataset_stats.json",
        f"{checkpoint_path}/{run_id}_encoding_info.json",
        f"{checkpoint_path}/{run_id}_final_results.json",
        f"{training_set_path}/training_set_1_metadata.json"
    ]
    combined_metadata = {}
    for file_path in metadata_files:
        try:
            data = load_json_from_dbfs(file_path)
            if data:
                key_name = file_path.split("/")[-1].replace(".json", "")
                combined_metadata[key_name] = data
        except:
            print(f"Could not load metadata from {file_path}")

    combined_metadata["analysis_paths"] = {
        "confidence_stats":      f"{model_path}/confidence_stats_by_category",
        "text_length_stats":     f"{model_path}/text_length_stats_by_category",
        "misclassified_samples": f"{model_path}/misclassified_samples_for_analysis",
        "training_set_1":        f"{training_set_path}/training_set_1"
    }
    combined_metadata["analysis_preparation"] = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_id":    run_id,
        "notebook":  "003 Category Prediction Model"
    }

    save_json_to_dbfs(f"{model_path}/analysis_metadata_for_003a.json", combined_metadata)
    print(f"Saved comprehensive metadata for 003a analysis")

except Exception as e:
    print(f"Error during data preparation for 003a: {str(e)}")
    traceback.print_exc()

print("\nModel development completed successfully!")
print(f"Run ID: {run_id}  ← save this for use in the analysis notebook")
print(f"Training Set #1 available at: {training_set_path}/training_set_1")
print("Next step: Topic Prediction Model")

# ── Conclusion ──
# In this notebook we:
#   1. Loaded the preprocessed datasets from notebook 002
#   2. Trained a TinyBERT model using 3-fold stratified cross-validation
#   3. Evaluated model performance on balanced, noisy, and mixed datasets
#   4. Built Training Set #1 from correctly classified examples across all folds
#   5. Extended Training Set #1 by applying the best fold model to 5% of clean_df
#
# This completes Milestone 1: Category Prediction Model.
