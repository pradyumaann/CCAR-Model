# CCAR Credit Risk Modeling Framework  

## 📌 Overview  
This project implements a **Comprehensive Capital Analysis and Review (CCAR)** style **credit risk modeling framework**. It demonstrates key regulatory components used by banks in **IFRS9/CECL expected credit loss (ECL) estimation** and **stress testing**.  

The framework includes:  
- **PD (Probability of Default)** model – Logistic Regression  
- **LGD (Loss Given Default)** model – Random Forest  
- **EAD (Exposure at Default)** model – Random Forest  
- **Expected Credit Loss (ECL)** calculation per **IFRS9/CECL**  
- **Stress Testing** (Baseline, Adverse, Severely Adverse scenarios)  
- **Model Validation** (AUC, RMSE, calibration, ROC curves)  
- **Model Recalibration** procedures  
- **Governance & Documentation** for regulatory compliance  

---

## ⚙️ Features  
- End-to-end **credit risk modeling pipeline**  
- Automated **sample portfolio data generator** for reproducibility  
- Robust **validation framework** with visualizations (ROC, calibration, scatter plots)  
- **Stress testing** with user-defined macroeconomic adjustments  
- **Governance log** for audit trails & compliance  
- Portable, modular design for **model development & validation roles**  

---

## 📊 Example Outputs  
- Total portfolio **ECL** under IFRS9 stages (1, 2, 3)  
- **Stress test results**: ECL, average PD, LGD, and stage migration under macroeconomic shocks  
- **Validation reports**: AUC for PD, RMSE for LGD/EAD, calibration curves  
- Automated **governance documentation** for audit & model risk management  

---

## 🚀 Quick Start  

```bash
# Clone repository
git clone https://github.com/yourusername/ccar-credit-risk-model.git
cd ccar-credit-risk-model

# Run demo
python ccar_model.py
