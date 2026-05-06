# 002 Data Preprocessing
#
# This notebook focuses on preprocessing the AskVA Inquiry dataset for our classification model.
# Based on findings from 001_Initial_Data_Analysis, we identified several key challenges
# that need to be addressed before model development.
#
# Summary of Initial Data Analysis Findings:
#   - Dataset Size: 106M total inquiries, 35.1M completed (statuscode = 2 or 722310003)
#   - Data Quality Issues:
#       - Category Naming Inconsistencies: 58 unique names found, 18 expected
#       - ~11.3M records (32%) have misclassified categories (topics/subtopics labeled as categories)
#   - Class Imbalance:
#       - Most represented: Education (46.90%)
#       - Least represented: VA Center for Minority Veterans (0.02%)
#
# Preprocessing Steps:
#   1. Filter to completed inquiries only
#   2. Clean and standardize description text
#   3. Remove misclassified entries and standardize category names
#   4. Balance dataset by sampling up to 3,000 entries per category
#   5. Create evaluation datasets (noisy + mixed) to test model robustness
#
# Output datasets (saved as Delta tables):
#   - completed_df : all completed inquiries
#   - clean_df     : completed + standardized category names, misclassifications removed
#   - balanced_df  : up to 3,000 samples per category
#   - noisy_df     : originally misclassified entries, remapped to correct categories
#   - mixed_df     : balanced sample + noisy data combined

# ── Imports ──────────────────────────────────────────────────────────────────

from pyspark.sql.functions import col, count, when, rand, size, lower, trim, length, regexp_replace, round, desc, lit
from pyspark.storagelevel import StorageLevel
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, BooleanType, DecimalType, DoubleType, LongType, StringType, TimestampType
import pandas as pd
import numpy as np
import torch
import time
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split, StratifiedKFold
import seaborn as sns
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    DataCollatorWithPadding,
    TrainingArguments,
    EarlyStoppingCallback
)
from datasets import Dataset
import os
import json
import re
from datetime import datetime

# ── CsvReader ─────────────────────────────────────────────────────────────────
# Custom VA utility for reading CSVs against a manifest schema (model.json).
# Handles type mapping between Athena/CDF data types and PySpark types,
# and applies schema enforcement on read.

class CsvReader:
    __athenaToPysparkDataTypeLookupDict = {
        'guid': StringType(),
        'boolean': BooleanType(),
        'double': DoubleType(),
        'int64': LongType(),
        'dateTime': TimestampType(),
        'string': StringType(),
        'decimal': DecimalType(18, 4),
        'bigInteger': LongType(),
        'dateTimeOffset': StringType()
    }

    __pysparkToSparkDataTypeLookupDict = {
        'StringType': 'string',
        'BooleanType': 'boolean',
        'DoubleType': 'double',
        'LongType': 'bigint',
        'TimestampType': 'timestamp',
        'DecimalType(18,4)': 'decimal(18,4)'
    }

    __defaultTimestampFormat = 'yyyy-MM-dd\'T\'HH:mm:ss\'Z\''

    __timestampFormatLookupDict = {}

    def __init__(self):
        pass

    def getDistinctDataTypesFromModelJsonTableAttributes(self, modelJsonTA):
        dataTypeSet = set([])
        for modelJsonTableAttribute in modelJsonTA:
            dataTypeSet.add(modelJsonTableAttribute['dataType'])
        return dataTypeSet

    def getModelJSONTableDefinitionByTableName(self, modelJson, tableName):
        for modelJsonTD in modelJson['entities']:
            if 'entityName' in modelJsonTD and modelJsonTD['entityName'] == tableName or \
               'name' in modelJsonTD and modelJsonTD['name'] == tableName:
                return modelJsonTD

    def buildSchemaFromModelJsonTableAttributes(self, modelJsonTA, dataTypeLookupDict):
        colDefinitions = []
        for attribute in modelJsonTA:
            newColDefinition = StructField(attribute['name'], dataTypeLookupDict[attribute['dataType']], True)
            colDefinitions.append(newColDefinition)
        return StructType(colDefinitions)

    def getSchemaFromModelJson(self, tableName, manifestPath):
        print('Reading from manifestPath ' + manifestPath)
        try:
            structuresDf = spark.read.json(manifestPath)
            print('Read manifest')
            structures = structuresDf.collect()[0]
            print('Collected manifest')
            thisModelJsonTD = self.getModelJSONTableDefinitionByTableName(structures, tableName)
            print('Acquired thisModelJsonTD')

            if not thisModelJsonTD:
                raise ValueError(f"Table {tableName} not found in manifest")

            distinctDataTypes = self.getDistinctDataTypesFromModelJsonTableAttributes(thisModelJsonTD['attributes'])
            print('Acquired distinctDataTypes')

            setOfDatatypesNotCovered = distinctDataTypes - set(self.__athenaToPysparkDataTypeLookupDict.keys())
            assert distinctDataTypes.issubset(set(self.__athenaToPysparkDataTypeLookupDict.keys())), \
                'Error encountered in ' + tableName + ', check that all datatypes are covered (' + str(setOfDatatypesNotCovered) + ')'
            print('Asserted all data types covered')

            thisPysparkSchema = self.buildSchemaFromModelJsonTableAttributes(
                thisModelJsonTD['attributes'], self.__athenaToPysparkDataTypeLookupDict)
            print('Loaded schema for ' + tableName + ' from model.json (' + str(len(thisPysparkSchema)) + ' columns)')

            return thisPysparkSchema
        except Exception as e:
            print(f"Error reading schema from manifest: {str(e)}")
            raise

    def applySchemaToDf(self, df, targetSchema):
        queryStrings = []
        sharedColumnCount = min(len(targetSchema), len(df.schema))

        for i in range(0, sharedColumnCount):
            targetCol = targetSchema[i]
            sourceCol = df.schema[i]
            if i == sharedColumnCount - 1 and targetCol.dataType == sourceCol.dataType:
                queryStrings.append('CASE WHEN {0} = \'\\r\' THEN CAST(NULL AS string) ELSE {0} END AS {1}'.format(
                    sourceCol.name, targetCol.name))
            elif targetCol.dataType != sourceCol.dataType:
                if targetCol.dataType == TimestampType():
                    if targetCol.name in self.__timestampFormatLookupDict:
                        queryStrings.append('to_timestamp(' + sourceCol.name + ',\'' + self.__timestampFormatLookupDict[targetCol.name] + '\') AS ' + targetCol.name)
                    else:
                        queryStrings.append('to_timestamp(' + sourceCol.name + ',\'' + self.__defaultTimestampFormat + '\') AS ' + targetCol.name)
                elif targetCol.dataType == BooleanType():
                    queryStrings.append(
                        'CASE WHEN CASE WHEN RIGHT({0}, 1) = \'\\r\' THEN CAST(LEFT({0}, LENGTH({0})-1) AS boolean) '
                        'ELSE CAST({0} AS boolean) END IS NULL THEN CAST(\'false\' AS boolean) '
                        'ELSE CAST({0} AS boolean) END AS {1}'.format(sourceCol.name, targetCol.name))
                else:
                    queryStrings.append('CAST(' + sourceCol.name + ' AS ' + self.__pysparkToSparkDataTypeLookupDict[str(targetCol.dataType)] + ') AS ' + targetCol.name)
            else:
                queryStrings.append(sourceCol.name + ' AS ' + targetCol.name)

        for i in range(len(df.schema), len(targetSchema)):
            targetCol = targetSchema[i]
            queryStrings.append('CAST(NULL AS ' + self.__pysparkToSparkDataTypeLookupDict[str(targetCol.dataType)] + ') AS ' + targetCol.name)

        return df.selectExpr(*queryStrings)

    def readCSV(self, csvPath, tableName=None, manifestPath=None):
        try:
            print(f"Attempting to read from path: {csvPath}")
            df = (spark.read.format('csv')
                  .option('sep', ',')
                  .option('quote', '"')
                  .option('escape', '"')
                  .option('lineSep', '\r\n')
                  .option('header', False)
                  .option('samplingRatio', 1.0)
                  .option('multiline', True)        # handles descriptions with embedded newlines
                  .option('mode', 'PERMISSIVE')     # logs corrupt records instead of failing
                  .option('columnNameOfCorruptRecord', 'calc_CORRUPT_DATA')
                  .option('ignoreLeadingWhiteSpace', True)
                  .option('ignoreTrailingWhiteSpace', True)
                  .option('nullValue', '')
                  .load(csvPath))

            print('Read CSV successfully')

            if manifestPath is None or tableName is None:
                return df
            else:
                thisSchema = self.getSchemaFromModelJson(tableName, manifestPath)
                print('Got schema')
                return self.applySchemaToDf(df, thisSchema)

        except Exception as e:
            print(f"Error in readCSV: {str(e)}")
            # fallback: infer schema directly from CSV headers if manifest read fails
            try:
                print("Attempting alternative read method...")
                df = (spark.read.format('csv')
                      .option("inferSchema", "true")
                      .option("header", "true")
                      .option("mode", "PERMISSIVE")
                      .load(csvPath))
                print("Alternative read successful")
                return df
            except Exception as e2:
                print(f"Alternative read also failed: {str(e2)}")
                raise


# ── Setup: Paths and Helpers ──────────────────────────────────────────────────

spark.sql("CLEAR CACHE")
spark.catalog.clearCache()
spark.conf.set("spark.sql.files.ignoreMissingFiles", "true")

# source data (VA government cloud storage)
containerPath = 'abfss://dataverse-vaveftprod-orge5120c9e@vac21dlsvdwsouthprod01.dfs.core.usgovcloudapi.net'
root = containerPath
manifestPath = root + '/model.json'
inquiry_filePath = root + '/iris_inquiry/Snapshot/'

# timestamped output path ensures runs don't overwrite each other
timestamp = int(time.time())
base_path = f"abfss://ci-temp@vac20dlsvdweastprod01.dfs.core.usgovcloudapi.net/askva_inquiry_classification_{timestamp}"

completed_df_path      = f"{base_path}/datasets/completed"
clean_df_path          = f"{base_path}/datasets/clean"
text_processed_df_path = f"{base_path}/datasets/text_processed"
balanced_df_path       = f"{base_path}/datasets/balanced"
noisy_df_path          = f"{base_path}/datasets/noisy"
mixed_df_path          = f"{base_path}/datasets/mixed"

print(f"Using base path with timestamp: {base_path}")
print('Container path:', containerPath)
print('Manifest path:', manifestPath)
print('File path:', inquiry_filePath)


def save_json_to_dbfs(path, data):
    """Persist a JSON checkpoint to DBFS for pipeline state tracking."""
    json_data = json.dumps(data)
    dbutils.fs.put(path, json_data, overwrite=True)
    print(f"JSON data saved to {path}")


csvReader = CsvReader()
inquiry_spark_df = csvReader.readCSV(inquiry_filePath, 'iris_inquiry', manifestPath)


# ── Step 1: Filter Completed Inquiries ───────────────────────────────────────
# statuscode 2 = completed, 722310003 = completed via legacy CRM system
# DISK_ONLY persistence used to reduce memory pressure on the 35M-row dataset

print("Step 1: Filtering completed inquiries...")

spark.sql("CLEAR CACHE")
spark.catalog.clearCache()

try:
    completed_df = (inquiry_spark_df
        .filter((col("statuscode") == 2) | (col("statuscode") == 722310003))
        .select(
            "iris_inquirycategoryname",
            "iris_inquirytopicname",
            "iris_inquirysubtopicname",
            "iris_description")
        .repartition(100)
        .persist(StorageLevel.DISK_ONLY))

    print("Materializing completed inquiries...")
    completed_count = completed_df.count()
    print(f"Completed inquiries: {completed_count:,}")

    print("\nCategory distribution in completed inquiries:")
    cat_dist = (completed_df
        .groupBy("iris_inquirycategoryname")
        .agg(count("*").alias("count"))
        .withColumn("percentage", F.round((col("count") / completed_count) * 100, 2))
        .orderBy(F.desc("count")))
    display(cat_dist)

    print("\nSaving completed dataset...")
    completed_df.write.format("delta").mode("overwrite").save(completed_df_path)
    print(f"Completed dataset saved to: {completed_df_path}")

    save_json_to_dbfs(f"{base_path}/preprocessing/completed_state.json", {
        "completed_df_count": completed_count,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

except Exception as e:
    print(f"Error during completed inquiries filtering: {str(e)}")
    raise


# ── Step 2: Text Preprocessing ────────────────────────────────────────────────
# Clean description text before passing to the model:
#   - Drop null, empty, or very short (<5 chars) descriptions
#   - Lowercase + strip whitespace
#   - Remove special characters while preserving punctuation

print("\nStep 2: Preprocessing text data...")

try:
    # profile description quality before cleaning
    desc_stats = (completed_df
        .select(
            count("*").alias("total_rows"),
            count(when(col("iris_description").isNull(), 1)).alias("null_descriptions"),
            count(when((col("iris_description").isNotNull()) & (trim(col("iris_description")) == ""), 1)).alias("empty_descriptions"),
            count(when(length(trim(col("iris_description"))) < 5, 1)).alias("very_short_descriptions")
        )
        .collect()[0])

    print(f"Initial description statistics:")
    print(f"Total rows: {desc_stats['total_rows']:,}")
    print(f"Null descriptions: {desc_stats['null_descriptions']:,} ({desc_stats['null_descriptions']/desc_stats['total_rows']:.2%})")
    print(f"Empty descriptions: {desc_stats['empty_descriptions']:,} ({desc_stats['empty_descriptions']/desc_stats['total_rows']:.2%})")
    print(f"Very short descriptions (<5 chars): {desc_stats['very_short_descriptions']:,} ({desc_stats['very_short_descriptions']/desc_stats['total_rows']:.2%})")

    def clean_text_udf(text):
        import re
        if text is None:
            return None
        text = re.sub(r'[^\w\s.,!?-]', '', str(text))  # strip special chars, keep punctuation
        text = ' '.join(text.split())                   # normalize whitespace
        return text

    clean_text = F.udf(clean_text_udf, StringType())

    print("\nApplying text preprocessing...")
    text_processed_df = (completed_df
        .filter(
            col("iris_description").isNotNull() &
            (trim(col("iris_description")) != "") &
            (length(trim(col("iris_description"))) >= 5)
        )
        .withColumn("iris_description",
                    clean_text(lower(trim(col("iris_description")))))
        .persist(StorageLevel.MEMORY_AND_DISK))

    print("Materializing text-processed dataset...")
    processed_count = text_processed_df.count()
    print(f"Rows after text preprocessing: {processed_count:,}")
    print(f"Removed {completed_df.count() - processed_count:,} rows with empty or null descriptions")

    print("\nDescription length statistics after preprocessing:")
    text_length_stats = (text_processed_df
        .withColumn("description_length", length(col("iris_description")))
        .select(
            F.min("description_length").alias("min_length"),
            F.max("description_length").alias("max_length"),
            F.avg("description_length").alias("avg_length"),
            F.expr("percentile_approx(description_length, 0.5)").alias("median_length"),
            F.expr("percentile_approx(description_length, 0.9)").alias("90th_percentile")
        )
        .collect()[0])

    print(f"Min length: {text_length_stats['min_length']}")
    print(f"Max length: {text_length_stats['max_length']}")
    print(f"Average length: {text_length_stats['avg_length']:.2f}")
    print(f"Median length: {text_length_stats['median_length']}")
    print(f"90th percentile length: {text_length_stats['90th_percentile']}")

    print("\nSaving text processed dataset...")
    text_processed_df.write.format("delta").mode("overwrite").save(text_processed_df_path)
    print(f"Text processed dataset saved to: {text_processed_df_path}")

    # swap reference so all downstream steps use the cleaned text
    completed_df.unpersist()
    completed_df = text_processed_df

    save_json_to_dbfs(f"{base_path}/preprocessing/text_processed_state.json", {
        "text_processed_df_count": processed_count,
        "text_length_stats": {
            "min_length": text_length_stats['min_length'],
            "max_length": text_length_stats['max_length'],
            "avg_length": float(text_length_stats['avg_length']),
            "median_length": text_length_stats['median_length'],
            "90th_percentile": text_length_stats['90th_percentile']
        },
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

except Exception as e:
    print(f"Error during text preprocessing: {str(e)}")
    raise


# ── Step 3: Clean and Standardize Categories ──────────────────────────────────
# Two issues to resolve:
#   1. Misclassified entries: topic/subtopic values incorrectly stored as category names
#      (identified during EDA — likely caused by CRM form changes over time)
#   2. Naming inconsistencies: same category referred to by multiple name variants
#      (e.g. 'VA Health Care' vs 'Health Care' vs 'Health care')
#
# Strategy: filter out misclassified entries entirely, then apply a mapping dict
# to normalize the remaining category names to the 18 canonical labels.

print("\nStep 3: Applying category mapping...")

try:
    # entries where category field contains a topic or subtopic value instead
    misclassified_categories = [
        'Women\'s health services',
        'CHAMPVA benefits', 'Work Study', 'Claim status', 'GI Bill',
        'Post-9/11 GI Bill', 'Post-9/11 GI Bill (Chapter 33)',
        'Compensation Debt', 'Drill Pay Debt', 'Drill pay overpayments',
        'Medical Care Concerns at a VA Medical Facility', 'Health/Medical Programs',
        'CHAMPVA- Family Member Health & Medical Programs',
        'Health and Medical Programs for Family Members',
        'Filing for compensation benefits', 'Status of a pending claim',
        'Home Loan Certificate of Eligibility (COE) or Restoration of Entitlement (ROE)',
        'Add requests', 'Adding requests', 'Health/Medical  Programs', 'How to file a claim',
        'Women Veterans Health Care', 'Benefits'
    ]

    # maps legacy/variant names to canonical category labels (sourced from VA taxonomy Excel doc)
    category_mapping = {
        'Education (Ch.30, 33, 35, 1606, etc. & Work Study)': 'Education benefits and work study',
        'Compensation (Service-Connected Bens)':               'Disability compensation',
        'VA Health Care':                                      'Health care',
        'Health Care':                                         'Health care',
        'Veteran Affairs - Debt':                              'Debt for benefit overpayments and health care copay bills',
        'Veteran Affairs  - Debt':                             'Debt for benefit overpayments and health care copay bills',
        'Appeals of Denied Claims':                            'Decision reviews and appeals',
        'Technical, Password and Access Problems':             'Sign in and technical issues',
        'Home Loan Guaranty/All VA Mortgage Issues':           'Housing assistance and home loans',
        'Veteran Readiness and Employment':                    'Veteran Readiness and Employment',
        'Survivor Benefits':                                   'Survivor benefits',
        'Burial & Memorial Benefits (NCA)':                    'Burials and memorials',
        'Pension (Non-Service-Connected Bens)':                'Pension',
        'Benefits Issues Outside the US':                      'Benefits issues outside the U.S.',
        'Veteran Identification Card (VIC)':                   'Veteran ID Card (VIC)',
        'Defense Enrollment Eligibility Reporting System (DEERS)': 'Defense Enrollment Eligibility Reporting System (DEERS)',
        'Life Insurance':                                      'Life insurance',
        'Fiduciary Program (Guardians/Custodians)':            'Guardianship, custodianship, or fiduciary issues',
        'Women Veterans\' Issues':                             'Center for Women Veterans',
        'VA Center for Women Veterans':                        'Center for Women Veterans',
        'VA Center for Minority Veterans':                     'Center for Minority Veterans'
    }

    # build a chained when() expression for the mapping
    mapping_expr = when(col("iris_inquirycategoryname").isNull(), "Unknown")
    for old_cat, new_cat in category_mapping.items():
        mapping_expr = mapping_expr.when(col("iris_inquirycategoryname") == old_cat, new_cat)
    mapping_expr = mapping_expr.otherwise(col("iris_inquirycategoryname"))

    print("\nApplying cleaning and mapping...")
    clean_df = (completed_df
        .filter(~col("iris_inquirycategoryname").isin(misclassified_categories))
        .withColumn("iris_inquirycategoryname", mapping_expr)
        .persist(StorageLevel.MEMORY_AND_DISK))

    print("Materializing clean dataset...")
    clean_count = clean_df.count()
    print(f"Clean entries: {clean_count:,}")
    print(f"Removed {completed_df.count() - clean_count:,} entries with misclassified categories")

    print("\nCategory distribution after cleaning:")
    clean_dist = (clean_df
        .groupBy("iris_inquirycategoryname")
        .agg(count("*").alias("count"))
        .withColumn("percentage", F.round((col("count") / clean_count) * 100, 2))
        .orderBy(F.desc("count")))
    display(clean_dist)

    print("\nSaving clean dataset...")
    clean_df.write.format("delta").mode("overwrite").save(clean_df_path)
    print(f"Clean dataset saved to: {clean_df_path}")

    save_json_to_dbfs(f"{base_path}/preprocessing/clean_state.json", {
        "clean_df_count": clean_count,
        "removed_count": completed_df.count() - clean_count,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

except Exception as e:
    print(f"Error during category cleaning: {str(e)}")
    raise


# ── Step 4: Create Balanced Dataset ───────────────────────────────────────────
# Class imbalance ratio in clean_df is ~2,000:1 (Education vs. Minority Veterans).
# Strategy: cap each category at 3,000 samples; keep all samples for underrepresented
# categories that fall below that threshold.

print("\nStep 4: Creating balanced dataset...")

try:
    SAMPLES_PER_CATEGORY = 3000

    category_counts = (clean_df
        .groupBy("iris_inquirycategoryname")
        .agg(count("*").alias("count"))
        .collect())

    sampled_dfs = []

    for category_row in category_counts:
        category_name = category_row.iris_inquirycategoryname
        category_count = category_row['count']

        print(f"Sampling from {category_name} (total: {category_count:,})")

        if category_count >= SAMPLES_PER_CATEGORY:
            category_sample = (clean_df
                .filter(col("iris_inquirycategoryname") == category_name)
                .orderBy(rand())
                .limit(SAMPLES_PER_CATEGORY))
        else:
            # keep all available samples for underrepresented categories
            print(f"Warning: {category_name} has fewer than {SAMPLES_PER_CATEGORY:,} entries ({category_count:,})")
            category_sample = clean_df.filter(col("iris_inquirycategoryname") == category_name)

        sampled_dfs.append(category_sample)

    print("\nCombining samples...")
    balanced_df = sampled_dfs[0]
    for df in sampled_dfs[1:]:
        balanced_df = balanced_df.union(df)
        time.sleep(1)  # brief pause to avoid overwhelming the cluster during union chain

    balanced_df = balanced_df.persist(StorageLevel.MEMORY_AND_DISK)

    print("\nMaterializing final balanced dataset...")
    balanced_count = balanced_df.count()
    print(f"Balanced entries: {balanced_count:,}")

    print("\n=== Final Distribution ===")
    balanced_dist = (balanced_df
        .groupBy("iris_inquirycategoryname")
        .agg(count("*").alias("count"))
        .orderBy(F.desc("count")))
    display(balanced_dist)

    print("\nSaving balanced dataset...")
    balanced_df.write.format("delta").mode("overwrite").save(balanced_df_path)
    print(f"Balanced dataset saved to: {balanced_df_path}")

    save_json_to_dbfs(f"{base_path}/preprocessing/balanced_state.json", {
        "balanced_df_count": balanced_count,
        "samples_per_category": SAMPLES_PER_CATEGORY,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

except Exception as e:
    print(f"Error during dataset balancing: {str(e)}")
    raise


# ── Step 5: Create Evaluation Datasets (Noisy + Mixed) ───────────────────────
# noisy_df: entries originally misclassified (topic/subtopic as category),
#           remapped to their correct parent category — tests model on messier real-world data
# mixed_df: 3,000 balanced samples + full noisy set — simulates a mixed-quality production feed

print("\nStep 5: Creating evaluation datasets...")

try:
    # maps each misclassified category name to its correct parent category
    misclassification_mapping = {
        'Women\'s health services':         'Center for Women Veterans',
        'CHAMPVA benefits':                  'Health care',
        'Work Study':                        'Education benefits and work study',
        'Claim status':                      'Decision reviews and appeals',
        'GI Bill':                           'Education benefits and work study',
        'Post-9/11 GI Bill':                 'Education benefits and work study',
        'Post-9/11 GI Bill (Chapter 33)':    'Education benefits and work study',
        'Compensation Debt':                 'Debt for benefit overpayments and health care copay bills',
        'Drill Pay Debt':                    'Debt for benefit overpayments and health care copay bills',
        'Drill pay overpayments':            'Debt for benefit overpayments and health care copay bills',
        'Medical Care Concerns at a VA Medical Facility': 'Health care',
        'Health/Medical Programs':           'Health care',
        'CHAMPVA- Family Member Health & Medical Programs': 'Health care',
        'Health and Medical Programs for Family Members':   'Health care',
        'Filing for compensation benefits':  'Disability compensation',
        'Status of a pending claim':         'Disability compensation',
        'Home Loan Certificate of Eligibility (COE) or Restoration of Entitlement (ROE)': 'Housing assistance and home loans',
        'Add requests':                      'Sign in and technical issues',
        'Adding requests':                   'Sign in and technical issues',
        'Health/Medical  Programs':          'Health care',
        'How to file a claim':               'Disability compensation',
        'Women Veterans Health Care':        'Center for Women Veterans'
    }

    misclassification_mapping = {k: v for k, v in misclassification_mapping.items()
                                  if v != "Unknown Category"}

    # build chained when() mapping expression for noisy categories
    mapping_expr = when(col("original_category").isNull(), "REMOVE")
    for old_cat, new_cat in misclassification_mapping.items():
        mapping_expr = mapping_expr.when(col("original_category") == old_cat, new_cat)
    mapping_expr = mapping_expr.otherwise("REMOVE")

    misclassified_categories_list = list(misclassification_mapping.keys())

    print("\nCreating base dataframe for noisy dataset...")
    base_df = (completed_df
        .filter(col("iris_inquirycategoryname").isin(misclassified_categories_list))
        .withColumn("original_category", col("iris_inquirycategoryname")))

    category_counts = base_df.groupBy("original_category").count().collect()

    def calculate_sample_size(count, category):
        """
        Cap sample sizes to prevent GI Bill (very high volume) from dominating,
        while keeping all samples from rare misclassified categories.
        """
        if category == 'GI Bill':
            return 1000
        elif count > 500:
            return 830
        else:
            return count

    print("\nSampling from misclassified categories...")
    sampled_dfs = []
    for row in category_counts:
        category = row['original_category']
        count_val = row['count']
        sample_size = calculate_sample_size(count_val, category)

        print(f"Sampling {sample_size} records from category: {category} (total available: {count_val})")
        mapped_category = misclassification_mapping.get(category, "REMOVE")

        category_sample = (base_df
            .filter(col("original_category") == category)
            .orderBy(rand())
            .limit(sample_size)
            .withColumn("iris_inquirycategoryname", lit(mapped_category)))

        sampled_dfs.append(category_sample)

    print("\nCombining noisy samples...")
    noisy_df = sampled_dfs[0]
    for df in sampled_dfs[1:]:
        noisy_df = noisy_df.union(df)

    noisy_df = (noisy_df
        .filter(col("iris_inquirycategoryname") != "REMOVE")
        .persist(StorageLevel.MEMORY_AND_DISK))

    print("\nVerifying noisy dataset categories after sampling and mapping:")
    display(noisy_df.groupBy("iris_inquirycategoryname", "original_category").count().orderBy("count", ascending=False))

    noisy_count = noisy_df.count()
    print(f"Noisy dataset entries: {noisy_count:,}")

    print("\nSaving noisy dataset...")
    noisy_df.write.format("delta").mode("overwrite").save(noisy_df_path)
    print(f"Noisy dataset saved to: {noisy_df_path}")

    # take a small balanced sample to combine with noisy data
    print("\nCreating balanced sample for mixed dataset...")
    balanced_sample_df = (balanced_df
        .orderBy(rand())
        .limit(3000)
        .persist(StorageLevel.MEMORY_AND_DISK))

    print("\nVerifying balanced sample categories:")
    display(balanced_sample_df.groupBy("iris_inquirycategoryname").count().orderBy("count", ascending=False))

    print("\nCreating mixed dataset...")
    mixed_df = balanced_sample_df.union(
        noisy_df.select("iris_inquirycategoryname", "iris_inquirytopicname",
                        "iris_inquirysubtopicname", "iris_description")
    ).persist(StorageLevel.MEMORY_AND_DISK)

    mixed_count = mixed_df.count()
    print(f"Mixed dataset entries: {mixed_count:,}")

    print("\nVerifying mixed dataset categories:")
    display(mixed_df.groupBy("iris_inquirycategoryname").count().orderBy("count", ascending=False))

    print("\nSaving mixed dataset...")
    mixed_df.write.format("delta").mode("overwrite").save(mixed_df_path)
    print(f"Mixed dataset saved to: {mixed_df_path}")

    save_json_to_dbfs(f"{base_path}/preprocessing/evaluation_datasets_state.json", {
        "noisy_df_count": noisy_count,
        "mixed_df_count": mixed_count,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

except Exception as e:
    print(f"Error creating evaluation datasets: {str(e)}")
    raise


# ── Step 6: Verification and Summary ─────────────────────────────────────────

print("\nStep 6: Verification and Summary...")

try:
    # reload from Delta to confirm writes succeeded
    completed_df_verify = spark.read.format("delta").load(completed_df_path)
    clean_df_verify      = spark.read.format("delta").load(clean_df_path)
    balanced_df_verify   = spark.read.format("delta").load(balanced_df_path)
    noisy_df_verify      = spark.read.format("delta").load(noisy_df_path)
    mixed_df_verify      = spark.read.format("delta").load(mixed_df_path)

    completed_count_verify = completed_df_verify.count()
    clean_count_verify     = clean_df_verify.count()
    balanced_count_verify  = balanced_df_verify.count()
    noisy_count_verify     = noisy_df_verify.count()
    mixed_count_verify     = mixed_df_verify.count()

    print(f"Completed Dataset Count: {completed_count_verify:,}")
    print(f"Clean Dataset Count:     {clean_count_verify:,}")
    print(f"Balanced Dataset Count:  {balanced_count_verify:,}")
    print(f"Noisy Dataset Count:     {noisy_count_verify:,}")
    print(f"Mixed Dataset Count:     {mixed_count_verify:,}")

    completed_cats = completed_df_verify.select("iris_inquirycategoryname").distinct().count()
    clean_cats     = clean_df_verify.select("iris_inquirycategoryname").distinct().count()
    balanced_cats  = balanced_df_verify.select("iris_inquirycategoryname").distinct().count()
    noisy_cats     = noisy_df_verify.select("iris_inquirycategoryname").distinct().count()
    mixed_cats     = mixed_df_verify.select("iris_inquirycategoryname").distinct().count()

    print(f"\nUnique categories — completed: {completed_cats}, clean: {clean_cats}, "
          f"balanced: {balanced_cats}, noisy: {noisy_cats}, mixed: {mixed_cats}")

    print("\nClass imbalance ratio (max count / min count):")

    for label, df in [("Completed", completed_df_verify),
                      ("Clean", clean_df_verify),
                      ("Balanced", balanced_df_verify)]:
        counts = df.groupBy("iris_inquirycategoryname").count()
        max_c  = counts.agg(F.max("count")).collect()[0][0]
        min_c  = counts.agg(F.min("count")).collect()[0][0]
        ratio  = max_c / min_c if min_c > 0 else float('inf')
        print(f"{label}: {max_c:,} / {min_c:,} = {ratio:.2f}:1")

    preprocessing_summary = {
        "original_data": {
            "completed_inquiries": completed_count_verify,
            "unique_categories": completed_cats,
            "class_imbalance_ratio": float(completed_count_verify)
        },
        "cleaned_data": {
            "clean_inquiries": clean_count_verify,
            "removed_inquiries": completed_count_verify - clean_count_verify,
            "unique_categories": clean_cats
        },
        "balanced_data": {
            "balanced_inquiries": balanced_count_verify,
            "unique_categories": balanced_cats
        },
        "evaluation_datasets": {
            "noisy_inquiries": noisy_count_verify,
            "mixed_inquiries": mixed_count_verify,
            "noisy_unique_categories": noisy_cats,
            "mixed_unique_categories": mixed_cats
        },
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    save_json_to_dbfs(f"{base_path}/preprocessing/summary.json", preprocessing_summary)

    # compare category distributions across the three main datasets
    completed_dist = completed_df_verify.groupBy("iris_inquirycategoryname").count().toPandas()
    clean_dist     = clean_df_verify.groupBy("iris_inquirycategoryname").count().toPandas()
    balanced_dist  = balanced_df_verify.groupBy("iris_inquirycategoryname").count().toPandas()

    top_10_categories = completed_dist.sort_values('count', ascending=False)['iris_inquirycategoryname'].tolist()[:10]
    bar_width = 0.25
    r1 = np.arange(len(top_10_categories))
    r2 = [x + bar_width for x in r1]
    r3 = [x + bar_width for x in r2]

    def get_count(df, category):
        match = df[df['iris_inquirycategoryname'] == category]
        return match['count'].values[0] if len(match) > 0 else 0

    completed_counts = [get_count(completed_dist, cat) for cat in top_10_categories]
    clean_counts     = [get_count(clean_dist, cat) for cat in top_10_categories]
    balanced_counts  = [get_count(balanced_dist, cat) for cat in top_10_categories]

    plt.figure(figsize=(15, 10))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    plt.bar(r1, completed_counts, width=bar_width, color=colors[0], label='Completed')
    plt.bar(r2, clean_counts,     width=bar_width, color=colors[1], label='Clean')
    plt.bar(r3, balanced_counts,  width=bar_width, color=colors[2], label='Balanced')
    plt.xlabel('Category')
    plt.ylabel('Count (log scale)')
    plt.title('Category Distribution Across Datasets (Top 10 Categories)')
    plt.xticks([r + bar_width for r in range(len(top_10_categories))], top_10_categories, rotation=45, ha='right')
    plt.yscale('log')
    plt.legend()
    plt.tight_layout()
    display(plt.gcf())

    print("\n=== Preprocessing Complete ===")
    print("All datasets have been successfully created and saved.")
    print("The dataset is now ready for model development (003_Model_Development).")

except Exception as e:
    print(f"Error in verification and summary: {str(e)}")
    raise

finally:
    # release cached dataframes to free cluster memory
    for df_name, df_obj in [('completed_df', locals().get('completed_df')),
                             ('clean_df', locals().get('clean_df')),
                             ('balanced_df', locals().get('balanced_df')),
                             ('noisy_df', locals().get('noisy_df')),
                             ('mixed_df', locals().get('mixed_df'))]:
        if df_obj is not None:
            df_obj.unpersist()
            print(f"Unpersisted {df_name}")


# ── Dataset Summary ───────────────────────────────────────────────────────────
#
# | Dataset   | Description                                                          | Size    |
# |-----------|----------------------------------------------------------------------|---------|
# | completed | Completed inquiries (statuscode 2 or 722310003)                      | ~35.6M  |
# | clean     | Completed + standardized categories, misclassifications removed      | ~27.7M  |
# | balanced  | Up to 3,000 samples per category                                     | ~54K    |
# | noisy     | Originally misclassified entries remapped to correct categories       | varies  |
# | mixed     | 3,000 balanced samples + full noisy set (robustness evaluation)      | varies  |