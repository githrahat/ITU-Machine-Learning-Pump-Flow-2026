# \# Machine Learning: Pump Flow Prediction

# 

# IT University of Copenhagen  

# BSc Data Science | Machine Learning | Autumn 2026

# 

# \## Project overview

# 

# This project investigates pump physics recovery and machine learning methods for predicting pump flow rates.

# 

# \## Repository structure

# 

# | Folder | Purpose |

# |---|---|

# | Data | Case 1 training and test datasets |

# | Case1\_EDA | Exploratory data analysis |

# | Task0 | Polynomial pump physics recovery |

# | M1\_M2\_final | Linear Regression, Decision Tree and FFNN |

# | M3\_Final | Histogram Gradient Boosting and Support Vector Regression |

# | Case2\_M4 | Case 2 EDA and Random Forest |

# | Supplementary\_Evaluation | Additional evaluation and robustness experiments |

# | Archive | Original group implementations and preliminary results |

# 

# \## Installation

# 

# The Case 1 workflow was tested using Python 3.12.

# 

# Install dependencies:

# 

# `python -m pip install -r requirements.txt`

# 

# \## Running Case 1

# 

# From the repository root:

# 

# `python run\_case1.py`

# 

# This runs exploratory data analysis, pump physics recovery, model training, hyperparameter selection and supplementary diagnostics.

# 

# \## Case 1 results

# 

# | Model | CV RMSE | Test MAE | Test RMSE | Test R² |

# |---|---:|---:|---:|---:|

# | Linear Regression | 1.2378 | 0.8337 | 1.1215 | 0.991370 |

# | Decision Tree | 1.6412 | 1.1619 | 1.4131 | 0.986299 |

# | FFNN | 0.9337 | 0.8079 | 1.0012 | 0.993122 |

# | Histogram Gradient Boosting | 1.0744 | 0.7110 | 0.8847 | 0.994629 |

# | Support Vector Regression | 0.6888 | 0.4674 | 0.6252 | 0.997318 |

# 

# Flow prediction errors are expressed in m³/h.

# 

# Task 0 achieved a test MAE of 8.3223 W, RMSE of 10.8594 W and R² of 0.999593.

# 

# \## Running Case 2

# 

# The Case 2 notebooks are located in `Case2\_M4/notebooks/`.

# 

# Case 2 requires its original datasets and a compatible scikit-learn environment. Independent reproduction remains pending.

# 

# \## Reproducibility and limitations

# 

# All five primary Case 1 models were successfully retrained on 16 December 2026. Custom Decision Tree and FFNN correctness checks passed.

# 

# Supplementary training experiments may reuse previously generated results. These experiments have not all been independently recomputed in the new environment.

# 

# Original group implementations are preserved in Archive for historical reference.

# 

# 

