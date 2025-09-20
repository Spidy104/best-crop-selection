# 🌾 Crop Yield Prediction for Sustainable Agriculture — Top 3 Winning Solution

This repository contains our solution for the **Crop Yield Prediction for Sustainable Agriculture**.  
We achieved **3rd place overall**, with judges particularly impressed by our **Deep Learning implementation and presentation**.

---

## = Problem Statement

Given soil and climate parameters (N, P, K, pH, rainfall, temperature, humidity), predict the most suitable crop to grow from **22 possible classes**.

The challenge involves:
- **Multi-class classification** with 22 crop types
- **Tabular data** with 7 numerical features
- **Real-world agricultural application** requiring high accuracy
- **Interpretability** for practical farming decisions

---

##  Methodology

### Data Preprocessing
- **Dataset:** `datasets/Crop_recommendation.csv`
- **StandardScaler** applied on all numerical features for normalization
- **LabelEncoder** used for crop categories (22 classes)
- **Reproducible train/test split** with fixed random state
- **Saved preprocessing artifacts:**
  - `scaler.joblib` - Feature scaling parameters
  - `label_encoder.joblib` - Label encoding mappings
  - `data_split.joblib` - Train/test indices for reproducibility

### Models Implemented

All training notebooks and scripts are organized within the `datasets/` folder.

#### 1. **Random Forest** 🌳
- **Notebook:** `rf.ipynb`
- **Model:** `rf_tuned_model.joblib`
- **Feature Analysis:** `rf_feature_importances.csv`
- Hyperparameter tuning with GridSearchCV
- Strong baseline performance with interpretable results

#### 2. **XGBoost** 
- **Notebook:** `xgboost_section.ipynb`
- **Model:** `xgb_best_model.joblib`
- **Feature Analysis:** `xgb_feature_importances.csv`
- Gradient boosting with advanced regularization
- Excellent performance on tabular data

#### 3. **LightGBM**
- **Notebook:** `lightgbm_stuff.ipynb`
- **Model:** `lgb_best_model.joblib`
- **Feature Analysis:** `lgb_feature_importances.csv`
- Fast training with competitive accuracy
- Memory-efficient gradient boosting

#### 4. **Ensemble Methods** 

**Voting Ensemble:**
- **Notebook:** `voting_notebook.ipynb`
- **Model:** `voting_ensemble.joblib`
- Hard voting across RF, XGBoost, and LightGBM
- Combines strengths of multiple algorithms

**Stacking Ensemble:**
- **Notebook:** `stacking_notebook.ipynb`
- **Model:** `stacking_ensemble.joblib`
- Meta-learner trained on base model predictions
- Advanced ensemble technique for maximum performance

#### 5. **Deep Learning (PyTorch)** 
- **Notebook:** `dl_trial.ipynb`
- **Architecture:** `crop_net_architecture`
- **Features:**
  - Multi-layer feedforward network
  - ReLU activations for non-linearity
  - Dropout layers for regularization
  - L2 weight regularization
  - Softmax output for probability distribution
- **Purpose:** Validate ML results and explore neural network potential
- **Achievement:** 99.3% accuracy, confirming dataset separability

---

## Results

### Model Performance Comparison

| Model               | Test Accuracy | Key Strengths                          |
|---------------------|---------------|----------------------------------------|
| Logistic Regression | ~88.0%        | Fast, interpretable baseline           |
| Random Forest       | 99.3%         | Feature importance, robust             |
| XGBoost             | 99.3%         | Advanced boosting, handles overfitting |
| LightGBM            | 99.3%         | Fast training, memory efficient        |
| Voting Ensemble     | **99.55%**    | Combines multiple algorithms           |
| Stacking Ensemble   | **99.55%**    | Meta-learning approach                 |
| Deep Neural Network | 99.3%         | High confidence scores (>0.9)          |

### Key Insights

- **Confusion matrices** showed nearly perfect classification across all 22 crop types
- **Ensemble methods** slightly outperformed individual models — consistent with best practices on **tabular data**
- **Deep Learning** confirmed dataset separability and provided strong confidence scores
- **Feature importances** revealed key agricultural factors for crop selection
- **Tree-based models** dominated due to tabular data nature

---

##  Repository Structure(Pardon for the clumsy structure)

```
datasets/
├── Crop_recommendation.csv         # Original dataset
├── rf.ipynb                       # Random Forest implementation
├── rf_tuned_model.joblib          # Trained RF model
├── rf_feature_importances.csv     # RF feature analysis
├── xgboost_section.ipynb          # XGBoost implementation  
├── xgb_best_model.joblib          # Trained XGB model
├── xgb_feature_importances.csv    # XGB feature analysis
├── lightgbm_stuff.ipynb           # LightGBM implementation
├── lgb_best_model.joblib          # Trained LGB model
├── lgb_feature_importances.csv    # LGB feature analysis
├── voting_notebook.ipynb          # Voting ensemble
├── voting_ensemble.joblib         # Trained voting model
├── stacking_notebook.ipynb        # Stacking ensemble
├── stacking_ensemble.joblib       # Trained stacking model
├── dl_trial.ipynb                 # Deep Learning (PyTorch)
├── crop_net_architecture          # Neural network architecture
├── label_encoder.joblib           # Label encoding mappings
├── scaler.joblib                  # Feature scaling parameters
├── data_split.joblib              # Reproducible data splits
└── split_save.py                  # Data splitting utility
```

---

## 🔧 Setup and Installation

### Requirements

```bash
pip install -r requirements.txt
```

**Key Libraries:**
- `scikit-learn` - Core ML algorithms and preprocessing
- `xgboost` - Gradient boosting framework
- `lightgbm` - Microsoft's gradient boosting
- `torch` - PyTorch for deep learning
- `pandas` - Data manipulation and analysis
- `numpy` - Numerical computing
- `matplotlib, seaborn` - Data visualization
- `joblib` - Model persistence

### Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Spidy104/best-crop-selection.git
   cd best-crop-selection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebooks:**
   ```bash
   jupyter notebook datasets/
   ```

4. **Load pre-trained models:**
   ```python
   import joblib
   
   # Load any trained model
   rf_model = joblib.load('rf_tuned_model.joblib')
   scaler = joblib.load('scaler.joblib')
   label_encoder = joblib.load('label_encoder.joblib')
   ```

---

## 🎯 Usage Example

```python
import joblib
import pandas as pd
import numpy as np

# Load the best ensemble model
ensemble_model = joblib.load('stacking_ensemble.joblib')
scaler = joblib.load('scaler.joblib')
label_encoder = joblib.load('label_encoder.joblib')

# Example prediction for new soil/climate data
new_data = np.array([[90, 42, 43, 6.5, 20.9, 82.0, 202.9]])  # N, P, K, pH, temp, humidity, rainfall
scaled_data = scaler.transform(new_data)
prediction = ensemble_model.predict(scaled_data)
recommended_crop = label_encoder.inverse_transform(prediction)[0]

print(f"Recommended crop: {recommended_crop}")
```

---

##  Hackathon Outcome

### Achievement Highlights

- **🥉 3rd Place Overall** 
- **🎯 Technical Excellence** in model implementation and evaluation
- **📊 Outstanding Presentation** of Deep Learning approach
- **🔬 Comprehensive Analysis** with multiple algorithm comparisons
- **⚡ Reproducible Pipeline** with saved models and preprocessing

### Judge Feedback

- Impressed by **robust ML pipeline** with proper preprocessing and validation
- Exceptional **Deep Learning presentation** demonstrating neural network potential
- Strong **ensemble methodology** showing advanced ML understanding
- Clear **documentation and reproducibility** of the entire workflow

---

## Technical Deep Dive

### Feature Engineering Insights

The dataset includes 7 key agricultural parameters:
- **Nitrogen (N):** Essential macronutrient for plant growth
- **Phosphorus (P):** Critical for root development and flowering
- **Potassium (K):** Important for water regulation and disease resistance
- **pH Level:** Soil acidity affecting nutrient availability
- **Temperature:** Climate factor influencing crop growth rates
- **Humidity:** Atmospheric moisture content
- **Rainfall:** Precipitation levels for water requirements

### Model Architecture Details

**Deep Neural Network:**
```python
CropNet(
  (layers): Sequential(
    (0): Linear(7, 128)
    (1): ReLU()
    (2): Dropout(0.3)
    (3): Linear(128, 64)
    (4): ReLU()
    (5): Dropout(0.2)
    (6): Linear(64, 22)
    (7): Softmax(dim=1)
  )
)

```

---

##  Future Enhancements

### Model Improvements
- **Advanced neural architectures** (TabNet, NODE)
- **AutoML frameworks** (AutoGluon, H2O.ai)
- **Feature engineering** with domain knowledge
- **Cross-validation strategies** for robust evaluation

### Deployment Considerations
- **Model serving** with FastAPI or Flask
- **Mobile app integration** for farmers
- **Real-time prediction** capabilities
- **Model monitoring** and retraining pipelines

---

##  Contributing

We welcome contributions to improve this crop classification solution:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add some improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## 📚 References

- **Crop Recommendation Dataset** - [Kaggle Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)
- **Scikit-learn Documentation** - ML algorithms and preprocessing
- **XGBoost Paper** - Chen & Guestrin, 2016
- **LightGBM Paper** - Ke et al., 2017
- **Ensemble Methods** - Dietterich, 2000

---

## License

MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- **Hackathon organizers** for the challenging problem statement
- **Agricultural domain experts** for dataset curation
- **Open-source ML community** for excellent libraries and tools
- **Team members** for collaborative effort and innovative approaches

---

**🌱 Built with passion for sustainable agriculture and machine learning excellence!**