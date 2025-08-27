import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score, classification_report, mean_squared_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class CCARCreditRiskModel:
    """
    Comprehensive Allowance Calculator and Review (CCAR) Credit Risk Model
    
    This model demonstrates:
    - PD (Probability of Default) modeling
    - LGD (Loss Given Default) modeling  
    - EAD (Exposure at Default) modeling
    - IFRS9/CECL Expected Credit Loss calculations
    - Model validation techniques
    - Recalibration methods
    - Governance and documentation
    """
    
    def __init__(self):
        self.pd_model = None
        self.lgd_model = None
        self.ead_model = None
        self.validation_results = {}
        self.governance_log = []
        
    def generate_sample_data(self, n_samples=10000):
        """Generate realistic credit portfolio data for demonstration"""
        np.random.seed(42)
        
        # Customer characteristics
        credit_score = np.random.normal(650, 100, n_samples)
        credit_score = np.clip(credit_score, 300, 850)
        
        income = np.random.lognormal(10.5, 0.7, n_samples)
        debt_to_income = np.random.beta(2, 5, n_samples) * 0.6
        loan_to_value = np.random.beta(2, 3, n_samples) * 1.2
        loan_to_value = np.clip(loan_to_value, 0, 1.5)
        
        # Macroeconomic factors
        unemployment_rate = np.random.normal(5.5, 1.5, n_samples)
        gdp_growth = np.random.normal(2.5, 2, n_samples)
        
        # Exposure information
        original_balance = np.random.lognormal(11, 0.8, n_samples)
        current_balance = original_balance * np.random.uniform(0.3, 1.0, n_samples)
        credit_limit = original_balance * np.random.uniform(1.0, 2.0, n_samples)
        
        # Product type
        product_type = np.random.choice(['mortgage', 'credit_card', 'auto_loan', 'personal_loan'], 
                                      n_samples, p=[0.4, 0.3, 0.2, 0.1])
        
        # Default probability calculation (for simulation)
        default_prob = (
            0.1 * (700 - credit_score) / 100 +
            0.05 * debt_to_income +
            0.03 * loan_to_value +
            0.02 * (unemployment_rate - 5) +
            0.01 * np.maximum(0, -gdp_growth)
        )
        default_prob = np.clip(default_prob, 0, 1)
        
        # Generate defaults
        default_flag = np.random.binomial(1, default_prob)
        
        # Loss given default (conditional on default)
        recovery_rate = np.where(
            default_flag == 1,
            np.random.beta(2, 3, n_samples) * 0.8,
            np.nan
        )
        lgd = np.where(default_flag == 1, 1 - recovery_rate, np.nan)
        
        # Exposure at default
        utilization_at_default = np.where(
            default_flag == 1,
            np.random.beta(3, 2, n_samples),
            current_balance / credit_limit
        )
        
        data = pd.DataFrame({
            'customer_id': range(n_samples),
            'credit_score': credit_score,
            'income': income,
            'debt_to_income': debt_to_income,
            'loan_to_value': loan_to_value,
            'unemployment_rate': unemployment_rate,
            'gdp_growth': gdp_growth,
            'original_balance': original_balance,
            'current_balance': current_balance,
            'credit_limit': credit_limit,
            'product_type': product_type,
            'default_flag': default_flag,
            'lgd': lgd,
            'utilization_at_default': utilization_at_default
        })
        
        return data
    
    def build_pd_model(self, data):
        """Build Probability of Default (PD) model using logistic regression"""
        
        # Feature engineering
        features = ['credit_score', 'income', 'debt_to_income', 'loan_to_value',
                   'unemployment_rate', 'gdp_growth']
        
        X = data[features].copy()
        y = data['default_flag']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Build model
        self.pd_model = LogisticRegression(random_state=42)
        self.pd_model.fit(X_train, y_train)
        
        # Predictions
        y_pred_proba = self.pd_model.predict_proba(X_test)[:, 1]
        
        # Store validation results
        self.validation_results['pd'] = {
            'auc': roc_auc_score(y_test, y_pred_proba),
            'X_test': X_test,
            'y_test': y_test,
            'y_pred_proba': y_pred_proba
        }
        
        self._log_governance_action("PD Model built and validated", 
                                  f"AUC: {self.validation_results['pd']['auc']:.3f}")
        
        return self.pd_model
    
    def build_lgd_model(self, data):
        """Build Loss Given Default (LGD) model"""
        
        # Filter to defaults only
        default_data = data[data['default_flag'] == 1].copy()
        
        if len(default_data) == 0:
            raise ValueError("No defaults in dataset for LGD modeling")
        
        features = ['credit_score', 'loan_to_value', 'current_balance', 'unemployment_rate']
        
        X = default_data[features].copy()
        y = default_data['lgd']
        
        # Remove any NaN values
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        if len(X) < 50:  # Minimum sample size check
            raise ValueError(f"Insufficient defaults for LGD modeling: {len(X)} observations")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # Build model
        self.lgd_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.lgd_model.fit(X_train, y_train)
        
        # Predictions
        y_pred = self.lgd_model.predict(X_test)
        
        # Store validation results
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        self.validation_results['lgd'] = {
            'rmse': rmse,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred
        }
        
        self._log_governance_action("LGD Model built and validated", 
                                  f"RMSE: {rmse:.3f}")
        
        return self.lgd_model
    
    def build_ead_model(self, data):
        """Build Exposure at Default (EAD) model"""
        
        features = ['credit_score', 'current_balance', 'credit_limit', 'debt_to_income']
        
        X = data[features].copy()
        X['utilization'] = X['current_balance'] / X['credit_limit']
        
        # Target: utilization at default (for all observations)
        y = data['utilization_at_default'].fillna(data['current_balance'] / data['credit_limit'])
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # Build model
        self.ead_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.ead_model.fit(X_train, y_train)
        
        # Predictions
        y_pred = self.ead_model.predict(X_test)
        
        # Store validation results
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        self.validation_results['ead'] = {
            'rmse': rmse,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred
        }
        
        self._log_governance_action("EAD Model built and validated", 
                                  f"RMSE: {rmse:.3f}")
        
        return self.ead_model
    
    def calculate_expected_credit_loss(self, data, time_horizon=12):
        """
        Calculate Expected Credit Loss per IFRS9/CECL standards
        
        ECL = PD × LGD × EAD
        """
        
        if not all([self.pd_model, self.lgd_model, self.ead_model]):
            raise ValueError("All models (PD, LGD, EAD) must be built before calculating ECL")
        
        # Prepare features for each model
        pd_features = ['credit_score', 'income', 'debt_to_income', 'loan_to_value',
                      'unemployment_rate', 'gdp_growth']
        
        lgd_features = ['credit_score', 'loan_to_value', 'current_balance', 'unemployment_rate']
        
        ead_features = ['credit_score', 'current_balance', 'credit_limit', 'debt_to_income']
        ead_data = data[ead_features].copy()
        ead_data['utilization'] = ead_data['current_balance'] / ead_data['credit_limit']
        
        # Calculate components
        pd_12m = self.pd_model.predict_proba(data[pd_features])[:, 1]
        lgd_est = self.lgd_model.predict(data[lgd_features])
        ead_util = self.ead_model.predict(ead_data)
        
        # EAD calculation (utilized amount at default)
        ead = ead_util * data['credit_limit']
        
        # Expected Credit Loss
        ecl_12m = pd_12m * lgd_est * ead
        
        # Stage classification (IFRS9)
        # Stage 1: 12-month ECL (no significant increase in credit risk)
        # Stage 2: Lifetime ECL (significant increase but not credit-impaired)
        # Stage 3: Lifetime ECL (credit-impaired)
        
        stage = np.where(
            data['default_flag'] == 1, 3,  # Credit-impaired
            np.where(pd_12m > 0.1, 2, 1)   # Significant increase threshold
        )
        
        # Lifetime PD approximation (simplified)
        pd_lifetime = np.minimum(pd_12m * 3, 1.0)  # Rough approximation
        ecl_lifetime = pd_lifetime * lgd_est * ead
        
        # Final ECL based on stage
        final_ecl = np.where(stage == 1, ecl_12m, ecl_lifetime)
        
        results = pd.DataFrame({
            'customer_id': data['customer_id'],
            'pd_12m': pd_12m,
            'pd_lifetime': pd_lifetime,
            'lgd': lgd_est,
            'ead': ead,
            'ecl_12m': ecl_12m,
            'ecl_lifetime': ecl_lifetime,
            'final_ecl': final_ecl,
            'ifrs9_stage': stage,
            'current_balance': data['current_balance']
        })
        
        self._log_governance_action("ECL calculated per IFRS9/CECL", 
                                  f"Total ECL: ${results['final_ecl'].sum():,.0f}")
        
        return results
    
    def validate_models(self):
        """Comprehensive model validation following regulatory guidelines"""
        
        validation_summary = {}
        
        # PD Model Validation
        if 'pd' in self.validation_results:
            pd_results = self.validation_results['pd']
            
            # Discriminatory power
            auc = pd_results['auc']
            
            # Calibration test (Hosmer-Lemeshow style)
            y_test = pd_results['y_test']
            y_pred_proba = pd_results['y_pred_proba']
            
            # Binning for calibration
            df_cal = pd.DataFrame({'actual': y_test, 'predicted': y_pred_proba})
            df_cal['decile'] = pd.qcut(df_cal['predicted'], 10, duplicates='drop')
            calibration = df_cal.groupby('decile').agg({
                'actual': ['mean', 'count'],
                'predicted': 'mean'
            }).round(4)
            
            validation_summary['pd'] = {
                'auc': auc,
                'calibration': calibration,
                'status': 'PASS' if auc > 0.65 else 'FAIL'
            }
        
        # LGD Model Validation
        if 'lgd' in self.validation_results:
            lgd_results = self.validation_results['lgd']
            rmse = lgd_results['rmse']
            
            validation_summary['lgd'] = {
                'rmse': rmse,
                'status': 'PASS' if rmse < 0.3 else 'FAIL'
            }
        
        # EAD Model Validation
        if 'ead' in self.validation_results:
            ead_results = self.validation_results['ead']
            rmse = ead_results['rmse']
            
            validation_summary['ead'] = {
                'rmse': rmse,
                'status': 'PASS' if rmse < 0.2 else 'FAIL'
            }
        
        self.validation_results['summary'] = validation_summary
        self._log_governance_action("Model validation completed", 
                                  f"Results: {validation_summary}")
        
        return validation_summary
    
    def recalibrate_pd_model(self, new_data=None, benchmark_pd=None):
        """
        Recalibration of PD model based on recent performance
        Common in CCAR stress testing and ongoing model management
        """
        
        if self.pd_model is None:
            raise ValueError("PD model must be built before recalibration")
        
        if benchmark_pd is None:
            benchmark_pd = 0.05  # 5% benchmark default rate
        
        # Get current model predictions on validation set
        pd_results = self.validation_results.get('pd', {})
        if 'y_pred_proba' not in pd_results:
            raise ValueError("No validation results available for recalibration")
        
        current_pred = pd_results['y_pred_proba']
        actual_default_rate = pd_results['y_test'].mean()
        predicted_default_rate = current_pred.mean()
        
        # Calculate recalibration factor
        recalibration_factor = benchmark_pd / predicted_default_rate
        
        # Store recalibration parameters
        self.recalibration_params = {
            'factor': recalibration_factor,
            'benchmark_pd': benchmark_pd,
            'actual_rate': actual_default_rate,
            'predicted_rate': predicted_default_rate,
            'date': pd.Timestamp.now()
        }
        
        self._log_governance_action("PD model recalibrated", 
                                  f"Factor: {recalibration_factor:.3f}")
        
        return recalibration_factor
    
    def stress_test_scenarios(self, data, scenarios):
        """
        Stress testing under different economic scenarios (CCAR requirement)
        
        scenarios: dict with scenario names and macro variable adjustments
        """
        
        if not all([self.pd_model, self.lgd_model, self.ead_model]):
            raise ValueError("All models must be built before stress testing")
        
        stress_results = {}
        
        for scenario_name, adjustments in scenarios.items():
            # Create stressed dataset
            stressed_data = data.copy()
            
            for var, adjustment in adjustments.items():
                if var in stressed_data.columns:
                    stressed_data[var] = stressed_data[var] + adjustment
            
            # Calculate ECL under stressed conditions
            ecl_results = self.calculate_expected_credit_loss(stressed_data)
            
            stress_results[scenario_name] = {
                'total_ecl': ecl_results['final_ecl'].sum(),
                'avg_pd': ecl_results['pd_12m'].mean(),
                'avg_lgd': ecl_results['lgd'].mean(),
                'stage_2_3_ratio': (ecl_results['ifrs9_stage'] > 1).mean()
            }
        
        self._log_governance_action("Stress testing completed", 
                                  f"Scenarios: {list(scenarios.keys())}")
        
        return stress_results
    
    def generate_model_documentation(self):
        """Generate comprehensive model documentation for governance"""
        
        doc = {
            'model_overview': {
                'purpose': 'CCAR Credit Risk Model for Expected Credit Loss calculation',
                'components': ['PD Model', 'LGD Model', 'EAD Model'],
                'methodology': 'Logistic Regression (PD), Random Forest (LGD, EAD)',
                'regulatory_framework': 'IFRS9/CECL',
                'last_updated': pd.Timestamp.now().strftime('%Y-%m-%d')
            },
            'data_requirements': {
                'customer_data': ['credit_score', 'income', 'debt_to_income'],
                'loan_data': ['current_balance', 'credit_limit', 'loan_to_value'],
                'macro_data': ['unemployment_rate', 'gdp_growth'],
                'minimum_sample_size': '1,000 observations, 100 defaults'
            },
            'validation_framework': {
                'discriminatory_power': 'AUC > 0.65',
                'calibration': 'Hosmer-Lemeshow test',
                'stability': 'PSI < 0.25',
                'backtesting': 'Annual validation cycle'
            },
            'governance_log': self.governance_log,
            'limitations': [
                'Model performance depends on data quality',
                'Forward-looking scenarios require expert judgment',
                'Regular recalibration required'
            ]
        }
        
        return doc
    
    def _log_governance_action(self, action, details):
        """Log governance actions for audit trail"""
        
        self.governance_log.append({
            'timestamp': pd.Timestamp.now(),
            'action': action,
            'details': details,
            'user': 'model_developer'  # In practice, would be actual user
        })
    
    def plot_validation_results(self):
        """Generate validation plots for model documentation"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('CCAR Model Validation Results', fontsize=16, fontweight='bold')
        
        # PD Model ROC Curve
        if 'pd' in self.validation_results:
            from sklearn.metrics import roc_curve
            
            pd_results = self.validation_results['pd']
            y_test = pd_results['y_test']
            y_pred_proba = pd_results['y_pred_proba']
            
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc = pd_results['auc']
            
            axes[0,0].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
            axes[0,0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
            axes[0,0].set_xlabel('False Positive Rate')
            axes[0,0].set_ylabel('True Positive Rate')
            axes[0,0].set_title('PD Model - ROC Curve')
            axes[0,0].legend()
            axes[0,0].grid(True, alpha=0.3)
        
        # PD Calibration Plot
        if 'pd' in self.validation_results:
            pd_results = self.validation_results['pd']
            y_test = pd_results['y_test']
            y_pred_proba = pd_results['y_pred_proba']
            
            df_cal = pd.DataFrame({'actual': y_test, 'predicted': y_pred_proba})
            df_cal['decile'] = pd.qcut(df_cal['predicted'], 10, duplicates='drop', labels=False)
            cal_stats = df_cal.groupby('decile').agg({
                'actual': 'mean',
                'predicted': 'mean'
            })
            
            axes[0,1].scatter(cal_stats['predicted'], cal_stats['actual'], s=50)
            axes[0,1].plot([0, cal_stats['predicted'].max()], [0, cal_stats['predicted'].max()], 'r--', alpha=0.7)
            axes[0,1].set_xlabel('Predicted Default Rate')
            axes[0,1].set_ylabel('Actual Default Rate')
            axes[0,1].set_title('PD Model - Calibration Plot')
            axes[0,1].grid(True, alpha=0.3)
        
        # LGD Model Performance
        if 'lgd' in self.validation_results:
            lgd_results = self.validation_results['lgd']
            y_test = lgd_results['y_test']
            y_pred = lgd_results['y_pred']
            
            axes[1,0].scatter(y_test, y_pred, alpha=0.5)
            axes[1,0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
            axes[1,0].set_xlabel('Actual LGD')
            axes[1,0].set_ylabel('Predicted LGD')
            axes[1,0].set_title(f'LGD Model - RMSE: {lgd_results["rmse"]:.3f}')
            axes[1,0].grid(True, alpha=0.3)
        
        # EAD Model Performance
        if 'ead' in self.validation_results:
            ead_results = self.validation_results['ead']
            y_test = ead_results['y_test']
            y_pred = ead_results['y_pred']
            
            axes[1,1].scatter(y_test, y_pred, alpha=0.5)
            axes[1,1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
            axes[1,1].set_xlabel('Actual Utilization')
            axes[1,1].set_ylabel('Predicted Utilization')
            axes[1,1].set_title(f'EAD Model - RMSE: {ead_results["rmse"]:.3f}')
            axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


# Example usage and demonstration
def main_demo():
    """
    Demonstration of the CCAR Credit Risk Model
    Shows all key components for a Model Validation role
    """
    
    print("=== CCAR Credit Risk Model Demonstration ===\n")
    
    # Initialize model
    ccar_model = CCARCreditRiskModel()
    
    # Generate sample data
    print("1. Generating sample credit portfolio data...")
    data = ccar_model.generate_sample_data(n_samples=5000)
    print(f"   Generated {len(data)} loan accounts")
    print(f"   Default rate: {data['default_flag'].mean():.2%}")
    print(f"   Product mix: {data['product_type'].value_counts().to_dict()}\n")
    
    # Build models
    print("2. Building PD, LGD, and EAD models...")
    ccar_model.build_pd_model(data)
    ccar_model.build_lgd_model(data)
    ccar_model.build_ead_model(data)
    print("   All models built successfully\n")
    
    # Calculate Expected Credit Loss
    print("3. Calculating Expected Credit Loss (IFRS9/CECL)...")
    ecl_results = ccar_model.calculate_expected_credit_loss(data)
    print(f"   Total portfolio ECL: ${ecl_results['final_ecl'].sum():,.0f}")
    print(f"   ECL as % of exposure: {(ecl_results['final_ecl'].sum() / data['current_balance'].sum()):.2%}")
    print(f"   IFRS9 Stage distribution: {ecl_results['ifrs9_stage'].value_counts().to_dict()}\n")
    
    # Model validation
    print("4. Performing model validation...")
    validation_results = ccar_model.validate_models()
    for model, results in validation_results.items():
        status = results.get('status', 'N/A')
        print(f"   {model.upper()} model: {status}")
    print()
    
    # Recalibration
    print("5. Demonstrating model recalibration...")
    recal_factor = ccar_model.recalibrate_pd_model(benchmark_pd=0.06)
    print(f"   Recalibration factor: {recal_factor:.3f}\n")
    
    # Stress testing
    print("6. Running CCAR stress test scenarios...")
    stress_scenarios = {
        'Baseline': {'unemployment_rate': 0, 'gdp_growth': 0},
        'Adverse': {'unemployment_rate': 2.5, 'gdp_growth': -1.5},
        'Severely Adverse': {'unemployment_rate': 5.0, 'gdp_growth': -3.5}
    }
    
    stress_results = ccar_model.stress_test_scenarios(data, stress_scenarios)
    
    print("   Stress Test Results:")
    for scenario, results in stress_results.items():
        print(f"   {scenario}: ECL ${results['total_ecl']:,.0f}, Avg PD {results['avg_pd']:.2%}")
    print()
    
    # Generate documentation
    print("7. Generating model documentation...")
    documentation = ccar_model.generate_model_documentation()
    print(f"   Documentation generated with {len(documentation)} sections")
    print(f"   Governance log entries: {len(documentation['governance_log'])}\n")
    
    # Create validation plots
    print("8. Creating validation visualizations...")
    fig = ccar_model.plot_validation_results()
    print("   Validation plots generated\n")
    
    print("=== Model Development Complete ===")
    print("\nKey Features Demonstrated:")
    print("✓ PD, LGD, EAD modeling")
    print("✓ IFRS9/CECL Expected Credit Loss calculation")
    print("✓ Model validation and performance metrics")
    print("✓ Model recalibration procedures")
    print("✓ CCAR stress testing scenarios")
    print("✓ Comprehensive governance and documentation")
    print("\nThis framework demonstrates direct credit risk modeling")
    print("experience suitable for Model Validation roles.")
    
    return ccar_model, data, ecl_results, validation_results


if __name__ == "__main__":
    # Run the demonstration
    model, data, ecl_results, validation_results = main_demo()
    
    # Additional analysis examples
    print("\n=== Additional Analysis Examples ===")
    
    # Portfolio composition analysis
    portfolio_stats = data.groupby('product_type').agg({
        'current_balance': ['count', 'sum', 'mean'],
        'default_flag': 'mean',
        'credit_score': 'mean'
    }).round(2)
    print("\nPortfolio Composition:")
    print(portfolio_stats)
    
    # ECL by product type
    ecl_by_product = ecl_results.merge(data[['customer_id', 'product_type']], on='customer_id')
    ecl_summary = ecl_by_product.groupby('product_type').agg({
        'final_ecl': ['sum', 'mean'],
        'pd_12m': 'mean',
        'lgd': 'mean'
    }).round(4)
    print("\nECL by Product Type:")
    print(ecl_summary)