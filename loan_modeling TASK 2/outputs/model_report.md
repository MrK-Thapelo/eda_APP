# Improved Logistic Regression Model

## Result

- Train rows: 84,683; test rows: 36,277.
- Best final model: `improved` logistic regression with L2=0.1.
- Test AUC: 0.8109.
- Test KS: 0.4734.
- Test Brier score: 0.1758.
- Benchmark context: older baseline AUC 0.68; LightGBM ceiling AUC 0.82.

## Model Comparison

| model | l2 | n_features | train_auc | test_auc | test_ks | test_brier |
| --- | --- | --- | --- | --- | --- | --- |
| improved | 0.1000 | 83 | 0.8152 | 0.8109 | 0.4734 | 0.1758 |
| improved | 0.0500 | 83 | 0.8152 | 0.8109 | 0.4733 | 0.1758 |
| improved | 0.0100 | 83 | 0.8152 | 0.8109 | 0.4733 | 0.1758 |
| improved | 0.0010 | 83 | 0.8152 | 0.8109 | 0.4733 | 0.1758 |
| baseline | 0.0100 | 54 | 0.7607 | 0.7616 | 0.3973 | 0.1978 |

## Feature Engineering Used

- Log transforms for income, loan amount, and revolving balance.
- Affordability and leverage ratios: loan-to-income, revolving-to-income, balance per open account.
- Credit-file and behaviour flags: no prior delinquency recorded, recent delinquency, thin file, high utilisation, high DTI.
- Interaction terms that remain linear after construction: interest-rate x DTI, interest-rate x utilisation, interest-rate x loan-to-income, thin-file x inquiries, and recent-delinquency x rate.
- WoE encoding for numeric risk bands and categorical levels, fitted only on the training split.
- L2-regularised logistic regression as the final model.

## Top WoE IV Signals

- `interest_rate`: 0.4057
- `months_since_last_delinquency`: 0.4048
- `log_income`: 0.3745
- `annual_income`: 0.3745
- `rate_x_loan_to_income`: 0.3696
- `no_prior_delinquency_recorded`: 0.3464
- `num_delinquencies_2yr`: 0.3416
- `recent_delinq_x_rate`: 0.2836
- `age`: 0.2520
- `delinquency_density`: 0.2512
- `recent_delinquency_flag`: 0.2455
- `rate_x_dti`: 0.2415

## Top Absolute Coefficients

| feature | coefficient | abs_coefficient |
| --- | --- | --- |
| std__loan_to_income | 2.1597 | 2.1597 |
| std__income_x_loan_ratio | -1.9717 | 1.9717 |
| woe__num_open_accounts | -1.2995 | 1.2995 |
| woe__application_month | -1.1290 | 1.1290 |
| woe__phone_verified | -1.1084 | 1.1084 |
| woe__application_dow | -1.1051 | 1.1051 |
| woe__home_ownership | -1.0064 | 1.0064 |
| woe__region | -0.9156 | 0.9156 |
| woe__months_at_current_address | -0.8230 | 0.8230 |
| woe__loan_purpose | -0.8093 | 0.8093 |
| woe__employment_length_years | -0.7193 | 0.7193 |
| woe__credit_utilisation_pct | -0.7134 | 0.7134 |
| woe__months_since_last_delinquency | -0.6397 | 0.6397 |
| woe__recent_inquiry_intensity | -0.5768 | 0.5768 |
| woe__num_hard_inquiries_6mo | -0.5768 | 0.5768 |
| woe__age | -0.5331 | 0.5331 |
| woe__email_domain_type | -0.5130 | 0.5130 |
| woe__income_x_loan_ratio | -0.4950 | 0.4950 |
| woe__months_since_oldest_account | -0.4743 | 0.4743 |
| woe__dti_ratio | 0.4200 | 0.4200 |

## Test Score Deciles

| decile | rows | defaults | avg_score | default_rate | capture_rate | cum_capture_rate |
| --- | --- | --- | --- | --- | --- | --- |
| 10.0000 | 3628.0000 | 1966.0000 | 0.8614 | 0.5419 | 0.3520 | 0.3520 |
| 9.0000 | 3628.0000 | 1121.0000 | 0.7080 | 0.3090 | 0.2007 | 0.5526 |
| 8.0000 | 3627.0000 | 823.0000 | 0.5905 | 0.2269 | 0.1473 | 0.7000 |
| 7.0000 | 3628.0000 | 535.0000 | 0.4880 | 0.1475 | 0.0958 | 0.7957 |
| 6.0000 | 3627.0000 | 393.0000 | 0.3947 | 0.1084 | 0.0704 | 0.8661 |
| 5.0000 | 3628.0000 | 247.0000 | 0.3141 | 0.0681 | 0.0442 | 0.9103 |
| 4.0000 | 3628.0000 | 203.0000 | 0.2404 | 0.0560 | 0.0363 | 0.9467 |
| 3.0000 | 3627.0000 | 156.0000 | 0.1755 | 0.0430 | 0.0279 | 0.9746 |
| 2.0000 | 3628.0000 | 88.0000 | 0.1194 | 0.0243 | 0.0158 | 0.9903 |
| 1.0000 | 3628.0000 | 54.0000 | 0.0645 | 0.0149 | 0.0097 | 1.0000 |

## Approval Policy Examples

- At a 70% approval strategy, approved portfolio default rate is 6.6%; declined applications contain 70.0% of all observed defaults.
- At an 80% approval strategy, approved portfolio default rate is 8.6%; declined applications contain 55.3% of all observed defaults.
- In this dashboard, precision means the default rate among declined applicants, while recall means the share of all actual defaults captured by the decline policy.

## Interpretation Notes

The model remains a logistic regression. The lift comes from making the input space more credit-risk aware, not from using a non-linear estimator. WoE features are especially useful for risk managers because each transformed variable can be inspected by bin, default rate, WoE, and IV before it enters the model.