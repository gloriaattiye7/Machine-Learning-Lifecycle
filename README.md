# Machine Learning lifecycle Project

## Students
- Markus Tiedemann
- Gloria Attiye
- Edobor yemi Aisosa

---
## Project Description
...

----

# Exploration Data Summary
- Dataset: 6,497 wines (4,898 white, 1,599 red) with 11 physicochemical features
- Missing Values: 2,492 total, handled via median imputation
- Class Imbalance: Only 19% high-quality wines (quality ≥ 7) - critical for classification
- Quality Range: 3-9 (no extreme scores), normally distributed around 5-6

# Multicollinearity Assessment
`Motivation: Following Cortez et al.'s note that "several of the attributes may be correlated, thus it makes sense to apply some sort of feature selection," we conducted VIF analysis to quantify multicollinearity.`

Multicollinearity occurs when two or more independent variables in a regression model are highly correlated.

- VIF Analysis: All features show low multicollinearity (VIF < 2.0)

- Highest Correlation: Free vs Total sulfur dioxide (r=0.551) - acceptable level

- Decision: No features removed due to multicollinearity concerns


# Feature Importance Analysis
`Motivation: Addressing Cortez et al.'s uncertainty about "we are not sure if all input variables are relevant" and their suggestion that "it could be interesting to test feature selection methods."`

Top 5 Predictive Features (Overall):
- Volatile Acidity (0.608) - Strong negative impact on quality

- Citric Acid (0.518) - High permutation importance indicates unique predictive value

- Alcohol (0.408) - #1 in RF importance but lower permutation impact

- Chlorides (0.324) - Consistent negative correlation

- Free Sulfur Dioxide (0.285) - Moderate predictive power

# Regression vs Classification Differences
Based off the result of feature selection using the same features for regression and classification analysis may not be the best approach

# RFE VALIDATION SUMMARY:
Our RFE analysis revealed distinct optimal feature strategies:
- REGRESSION: 9 features achieve equivalent performance to full feature set
- CLASSIFICATION: All 11 features are optimal


## Notes
1) Correlation-Based Filter Methods.
2) VIF measures how much the variance of a regression coefficient is increased due to multicollinearity.
A high VIF means a variable is highly related to others, which might make the model unstable and less reliable.
When you see a high variance inflation factor (VIF) for a variable, it’s tempting to immediately remove that variable from your model,
assuming it's causing multicollinearity. However, this can be a mistake because even if a variable has a high VIF, 
it could still be very important for predicting the outcome.
https://builtin.com/data-science/feature-importance
https://www.datacamp.com/tutorial/multicollinearity
So if you remove it without checking its importance score, your model might perform worse. 
3) Feature Importance score -- lower score means they aren't important for the model and can be removed.
4) TO know what feature contribute most to the predictive power of your model

