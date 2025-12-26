\# Student Performance Prediction



Machine Learning project for predicting student final grades using regression models.



\## Team: SIS-2208

\- Borgatin Ruslan

\- Valeriy Tsay

\- Amangeldiev Ali



\## Project Overview

Predict student final grades (G3, 0-20 scale) using:

\- \*\*Baseline:\*\* Linear Regression

\- \*\*Improved:\*\* Random Forest Regressor



\## Dataset

\- \*\*Source:\*\* UCI Student Performance Dataset

\- \*\*Students:\*\* 395

\- \*\*Features:\*\* 33 (demographic, academic, social)

\- \*\*Target:\*\* Final grade (G3)



\## Results

\- \*\*Random Forest RMSE:\*\* 2.654

\- \*\*Random Forest R²:\*\* 0.897

\- \*\*31% improvement\*\* over Linear Regression



\## Project Structure

```

├── data/                   # Dataset

├── notebooks/              # Jupyter notebooks (EDA, Preprocessing, Modeling)

├── reports/                # Final report (DOCX)

├── presentation/           # Presentation slides (PPTX)

├── requirements.txt        # Python dependencies

└── README.md

```



\## Installation

```bash

\# Create virtual environment

python -m venv venv



\# Activate (Windows)

venv\\Scripts\\activate



\# Install dependencies

pip install -r requirements.txt



\# Run Jupyter

jupyter notebook

```



\## Notebooks

1\. \*\*01\_data\_exploration.ipynb\*\* - EDA and visualizations

2\. \*\*02\_preprocessing.ipynb\*\* - Data cleaning and feature engineering

3\. \*\*03\_modeling.ipynb\*\* - Model training and evaluation



\## Key Findings

\- Previous grades (G1, G2) are strongest predictors (87% importance)

\- Random Forest outperforms Linear Regression by 31% (RMSE)

\- Average prediction error: ±1.9 grade points



\## License

Educational project - December 2025

