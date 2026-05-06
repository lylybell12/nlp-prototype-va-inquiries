# VA Inquiry Category Classification

**Last Updated:** 2025-01-30  

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset Overview](#dataset-overview)
- [Technical Details](#technical-details)
- [Team](#team)
- [Project Milestones](#project-milestones)
- [Resources](#resources)

## Project Overview

Developing a machine learning model to automate the categorization of AskVA inquiries. The system aims to predict appropriate categories for user inquiries, potentially eliminating the need for manual category selection in the AskVA form.

## Problem Statement

- **Manual Categorization Burden**: Users must manually select category, topic, and subtopic fields in AskVA forms
- **High Volume Processing**: 106M+ inquiry records require efficient automated classification
- **Consistency Requirements**: Need standardized, accurate categorization across all inquiries

## Current Solution

### Single-Label Category Classification
The system predicts one primary category per inquiry from 18 standardized VA service areas. This focused approach provides:
- **Fast Inference**: Single classification decision per inquiry
- **Clear Decision Boundary**: Each inquiry maps to three category options
- **Production Ready**: Simplified model suitable for real-time deployment

### Model Architecture
- **Base Model**: DistilBERT (distilbert-base-uncased)
- **Task**: Multi-class text classification
- **Input**: Inquiry description text (max 256 tokens)
- **Output**: Single category prediction with confidence score
- **Framework**: PyTorch with Transformers library

## Dataset Overview

### Data Volumes
- Total dataset size: 106M inquiries
- Completed inquiries: 35.1M
  - Defined as inquiries that received agent follow-up
  - Identified by statuscode = 2 or 722310003
- Potential misclassifications: 11.3M
  - Topics appearing under multiple categories

### Classification Targets
- Number of categories to predict: 18 unique categories
- Categories standardized to align with AskVA dictionary, including:
  - Education benefits and work study
  - Disability compensation
  - Health care
  - Debt for benefit overpayments and health care copay bills
  - Decision reviews and appeals
  - Sign in and technical issues
  - Veteran Readiness and Employment
  - Survivor benefits
  - Housing assistance and home loans
  - Veteran ID Card (VIC)
  - Burials and memorials
  - Life insurance
  - Defense Enrollment Eligibility Reporting System (DEERS)
  - Pension
  - Benefits issues outside the U.S.
  - Center for Women Veterans
  - Guardianship, custodianship, or fiduciary issues
  - Center for Minority Veterans

### Data Quality Considerations
- Original data showed severe class imbalance (from 46.90% to 0.02%)
- Implemented balanced sampling to ensure equal representation
- Excluded known problematic categories to improve data quality
- Applied standardized category naming for consistency

## Model Performance

### Cross-Validation Results
The model was evaluated using 3-fold cross-validation across three different dataset configurations to assess performance under various data quality conditions.

#### Balanced Dataset (Recommended for Production)
- **Mean Accuracy**: 83.38% (±0.08%)
- **Mean F1 Score**: 83.36% (±0.09%)
- **Consistency**: Very low variance indicating stable performance
- **Data Quality**: High-quality, balanced samples across all 18 categories

## Technical Implementation

### Model Files
```
model/
├── askva_model.pth          # Trained DistilBERT model (255.5 MB)
├── label_encoder.pkl        # Category label encoder (4.2 KB)
└── model_config.json        # Model configuration and metadata
```

### Source Code Structure
```
src/
├── config.py              # Configuration settings and parameters 
├── inference.py           # Model inference and prediction pipeline
├── main.py                # Main execution script and workflow
├── model.py               # Model architecture and definitions
├── preprocess.py          # Text preprocessing and data preparation
├── train.py               # Model training pipeline 
└── utils.py               # Utility functions and helpers
```

### Key Features
- **Text Preprocessing**: Standardized cleaning, tokenization, and encoding
- **Balanced Training**: Equal representation across categories during training
- **Early Stopping**: Prevents overfitting with validation monitoring
- **Label Encoding**: Systematic mapping between categories and model outputs

## Deployment

### API Integration
- **Framework**: Successfully integrated with Wrappuccino ML API wrapper
- **Endpoint**: RESTful API for real-time inference
- **Input Format**: JSON with inquiry text
- **Output Format**: Predicted category with confidence score

## Team

- **Project Manager:** Becky Phung
- **Data Science Team:**s
  - Jacob Cheriathundam
  - Lylybell Teran

## Project Milestones

1. **Category Prediction Model**
   - Use description/inquiry text alone from "completed" queries to predict category
   - Extract correctly categorized samples as "training set #1"

2. **Topic Prediction Model** SKIPPED
   - Use description/inquiry text and category to predict topic using training set #1
   - Extract correctly predicted topics as "training set #2"

3. **Subtopic Prediction Model** SKIPPED
   - Use description/inquiry text, category, and topic to predict subtopic using training set #2
   - Develop final model based on results

4. **Full Implementation**
   - Train full dataset of "completed" queries on final model

## Resources

### Reference Documentation
- [Category, Topic, and Subtopics (Excel)](https://dvagov.sharepoint.com/:x:/s/AskVA/EVG8tw_PczpMqOSzRe76ZVIBzIWubkOb_faxOnCfA1YPvA)
- [AVA Data Dictionary](https://dvagov.sharepoint.com/:x:/s/ITAVACRM/EccZTpzAX-1FmTtPooLsKuQBvHoFrS15DL6XMmS4qGit8w)

---

*Note: This is a living document and will be updated as the project progresses. Also note, due to very large dataset, I am unable to upload notebook cell outputs directly - please refer to the "outputs" or "figures" folder for the notebook results.*
