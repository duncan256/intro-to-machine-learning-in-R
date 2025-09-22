# ===============================================================
# 📊 Lung Cancer Risk Dataset Analysis
# ===============================================================

# Load the libraries
library(tidyverse)     # data cleaning and visualization
library(caret)         # machine learning utilities
library(randomForest)  # random forest
library(gbm)           # gradient boosting
library(e1071)         # SVM
library(pROC)          # ROC curves
library(rpart)         # decision trees
library(ranger)        # faster random forest
library(ROSE)          # oversampling for imbalance

set.seed(42)  # reproducibility

# ===============================================================
# 1. Load the dataset
# ===============================================================

df <- read_csv(here::here("data/lung_cancer_dataset.csv"))   # adjust path if needed
head(df);tail(df)   # open in RStudio viewer to inspect

# ===============================================================
# 2. Basic Exploration
# ===============================================================

dim(df)        # rows and columns
names(df)      # column names
str(df)        # data types
Hmisc::describe(df)    # quick stats

colSums(is.na(df))  # count missing values per column
sum(duplicated(df)) # check duplicates

# ===============================================================
# 3. Target variable (lung_cancer)
# ===============================================================

table(df$lung_cancer)                              # frequency counts
round(prop.table(table(df$lung_cancer))*100,2)     # percentages

ggplot(df, aes(x = lung_cancer)) +
  geom_bar(fill = "steelblue") +
  labs(title = "Lung Cancer Distribution")

# ===============================================================
# 4. Exploratory Data Analysis (just a few examples)
# ===============================================================

# # Gender vs Lung Cancer
# ggplot(df, aes(x = gender, fill = lung_cancer)) +
#   geom_bar(position = "dodge") +
#   labs(title = "Lung Cancer by Gender")
# 
# # COPD vs Lung Cancer
# ggplot(df, aes(x = copd_diagnosis, fill = lung_cancer)) +
#   geom_bar(position = "dodge") +
#   labs(title = "Lung Cancer by COPD Diagnosis")
# 
# # Age distribution by Lung Cancer
# ggplot(df, aes(x = age, fill = lung_cancer)) +
#   geom_histogram(bins = 30, alpha = 0.6, position = "identity") +
#   labs(title = "Age Distribution by Lung Cancer")
# 
# 
# 
# # ===============================================================
# # 📈 Exploratory Data Analysis (EDA) - Beginner Version
# # ===============================================================

# -----------------------------
# a. Gender vs Lung Cancer
# -----------------------------
gender_ct <- df %>%
  count(gender, lung_cancer) %>%
  group_by(gender) %>%
  mutate(pct = n / sum(n) * 100)

ggplot(gender_ct, aes(x = gender, y = pct, fill = lung_cancer)) +
  geom_col(position = "dodge") +
  labs(title = "Lung Cancer by Gender", y = "Percentage")

# -----------------------------
# c. Radon Exposure vs Lung Cancer
# -----------------------------
radon_ct <- df %>%
  count(radon_exposure, lung_cancer) %>%
  group_by(radon_exposure) %>%
  mutate(pct = n / sum(n) * 100)

ggplot(radon_ct, aes(x = radon_exposure, y = pct, fill = lung_cancer)) +
  geom_col(position = "dodge") +
  labs(title = "Lung Cancer by Radon Exposure", y = "Percentage")

# -----------------------------
# d. Asbestos Exposure vs Lung Cancer
# -----------------------------
asbestos_ct <- df %>%
  count(asbestos_exposure, lung_cancer) %>%
  group_by(asbestos_exposure) %>%
  mutate(pct = n / sum(n) * 100)

ggplot(asbestos_ct, aes(x = asbestos_exposure, y = pct, fill = lung_cancer)) +
  geom_col(position = "dodge") +
  labs(title = "Lung Cancer by Asbestos Exposure", y = "Percentage")

# -----------------------------
# e. Secondhand Smoke vs Lung Cancer
# -----------------------------
smoke_ct <- df %>%
  count(secondhand_smoke_exposure, lung_cancer) %>%
  group_by(secondhand_smoke_exposure) %>%
  mutate(pct = n / sum(n) * 100)

ggplot(smoke_ct, aes(x = secondhand_smoke_exposure, y = pct, fill = lung_cancer)) +
  geom_col(position = "dodge") +
  labs(title = "Lung Cancer by Secondhand Smoke Exposure", y = "Percentage")

# -----------------------------
# f. COPD Diagnosis vs Lung Cancer
# -----------------------------
copd_ct <- df %>%
  count(copd_diagnosis, lung_cancer) %>%
  group_by(copd_diagnosis) %>%
  mutate(pct = n / sum(n) * 100)

ggplot(copd_ct, aes(x = copd_diagnosis, y = pct, fill = lung_cancer)) +
  geom_col(position = "dodge") +
  labs(title = "Lung Cancer by COPD Diagnosis", y = "Percentage")

# -----------------------------
# g. Alcohol Consumption vs Lung Cancer
# -----------------------------
alcohol_ct <- df %>%
  count(alcohol_consumption, lung_cancer) %>%
  group_by(alcohol_consumption) %>%
  mutate(pct = n / sum(n) * 100)

ggplot(alcohol_ct, aes(x = alcohol_consumption, y = pct, fill = lung_cancer)) +
  geom_col(position = "dodge") +
  labs(title = "Lung Cancer by Alcohol Consumption", y = "Percentage")

# -----------------------------
# h. Family History vs Lung Cancer
# -----------------------------
fh_ct <- df %>%
  count(family_history, lung_cancer) %>%
  group_by(family_history) %>%
  mutate(pct = n / sum(n) * 100)

ggplot(fh_ct, aes(x = family_history, y = pct, fill = lung_cancer)) +
  geom_col(position = "dodge") +
  labs(title = "Lung Cancer by Family History", y = "Percentage")

# -----------------------------
# i. Age Distribution by Lung Cancer
# -----------------------------
ggplot(df, aes(x = age, fill = lung_cancer)) +
  geom_histogram(position = "identity", alpha = 0.5, bins = 30) +
  labs(title = "Age Distribution by Lung Cancer")

ggplot(df, aes(x = lung_cancer, y = age)) +
  geom_boxplot() +
  labs(title = "Age by Lung Cancer Status")

# -----------------------------
# j. Pack Years Distribution by Lung Cancer
# -----------------------------
ggplot(df, aes(x = pack_years, fill = lung_cancer)) +
  geom_histogram(position = "identity", alpha = 0.5, bins = 30) +
  labs(title = "Pack Years Distribution by Lung Cancer")

ggplot(df, aes(x = lung_cancer, y = pack_years)) +
  geom_boxplot() +
  labs(title = "Pack Years by Lung Cancer Status")
       

## 4. Correlation analysis==============================================
# Make a copy of the dataset
df_enc <- df

# Convert categorical variables to numeric codes so we can calculate correlation
df_enc$gender <- as.numeric(as.factor(df$gender))
df_enc$radon_exposure <- as.numeric(as.factor(df$radon_exposure))
df_enc$asbestos_exposure <- as.numeric(as.factor(df$asbestos_exposure))
df_enc$secondhand_smoke_exposure <- as.numeric(as.factor(df$secondhand_smoke_exposure))
df_enc$copd_diagnosis <- as.numeric(as.factor(df$copd_diagnosis))
df_enc$alcohol_consumption <- as.numeric(as.factor(df$alcohol_consumption))
df_enc$family_history <- as.numeric(as.factor(df$family_history))
df_enc$lung_cancer <- as.numeric(as.factor(df$lung_cancer))

# Compute correlation matrix
cor_matrix <- cor(df_enc, use = "pairwise.complete.obs")

# View correlations with lung_cancer
cor_matrix[ , "lung_cancer"]

# ---------------------------
# Visualize the correlation
# ---------------------------
library(reshape2)
library(ggplot2)

# Melt the correlation matrix into long format
melted <- melt(cor_matrix)

# Plot the heatmap
ggplot(melted, aes(x = Var1, y = Var2, fill = value)) +
  geom_tile(color = "white") +
  scale_fill_gradient2(low = "blue", high = "red", mid = "white",
                       midpoint = 0, limit = c(-1, 1), name = "Correlation") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1)) +
  labs(title = "Feature Correlation Matrix", x = "", y = "")

# Plot heatmap with values inside
ggplot(melted, aes(x = Var1, y = Var2, fill = value)) +
  geom_tile(color = "white") +
  scale_fill_gradient2(low = "blue", high = "red", mid = "white",
                       midpoint = 0, limit = c(-1, 1), name = "Correlation") +
  geom_text(aes(label = round(value, 2)), size = 3) +  # add correlation values inside
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1)) +
  labs(title = "Feature Correlation Matrix", x = "", y = "")

## 5. Chi-square for categorical variables=========================
# Gender vs lung cancer
table_gender <- table(df$gender, df$lung_cancer)
chisq.test(table_gender)

# Radon exposure vs lung cancer
table_radon <- table(df$radon_exposure, df$lung_cancer)
chisq.test(table_radon)

# Asbestos exposure vs lung cancer
table_asbestos <- table(df$asbestos_exposure, df$lung_cancer)
chisq.test(table_asbestos)

# Family history vs lung cancer
table_fh <- table(df$family_history, df$lung_cancer)
chisq.test(table_fh)

## T-tests for numerical variables

# checking for normality of the data before running a t-test

# checking age
ggplot(data = df, aes(age))+
  geom_histogram(fill = "skyblue", bins = 30)+
  theme_classic()+
  labs(title = "Distribution of age")

shapiro.test(df$age) # sample size if too big (must be between 3 and 5000 yet our sample size is 50000)

set.seed(123)  # for reproducibility
sample_data_age <- sample(df$age, 5000) # so we can sample
shapiro.test(sample_data_age) # P-Value is less than 0.05, hence data is not normally distributed

# alternatively we can use the anderson-Darling test with nortest package, which handles larger samples
library(nortest)

ad.test(df$age) # Anderson-Darling test gives a p-value less than 0.05, hence data is not normally distributed

ggplot(data = df, aes(pack_years))+
  geom_histogram(fill = "brown", bins = 30)+
  theme_classic()+
  labs(title = "Distribution of Pack Years")

shapiro.test(df$pack_years) # sample size if too big (must be between 3 and 5000 yet our sample size is 50000)

set.seed(123)  # for reproducibility
sample_data_pack <- sample(df$pack_years, 5000)
shapiro.test(sample_data_pack) # P-Value is less than 0.05, hence data is not normally distributed

# alternatively we can use the anderson-Darling test with nortest package, which handles larger samples
library(nortest)

ad.test(df$pack_years)  # Anderson-Darling test gives a p-value less than 0.05, hence data is not normally distributed
qqnorm(df$pack_years); qqline(df$pack_years)

# Age
wilcox.test(df$age[df$lung_cancer == "Yes"], df$age[df$lung_cancer == "No"])

# Pack years
wilcox.test(df$pack_years[df$lung_cancer == "Yes"], df$pack_years[df$lung_cancer == "No"])


# ===============================================================
# 6. Prepare dataset for ML
# ===============================================================

# Remove ID column if present
df_ml <- df %>% select(-patient_id)

# Target variable as factor
df_ml$lung_cancer <- as.factor(df_ml$lung_cancer)

# One-hot encoding
predictors <- setdiff(names(df_ml), "lung_cancer")
form <- as.formula(paste("~", paste(predictors, collapse = "+")))
dummies <- dummyVars(form, data = df_ml, fullRank = TRUE)
X <- as.data.frame(predict(dummies, df_ml))
y <- df_ml$lung_cancer

# ===============================================================
# 7. Train-Test Split
# ===============================================================

set.seed(42)
trainIndex <- createDataPartition(y, p = 0.8, list = FALSE)

X_train <- X[trainIndex, ]
X_test  <- X[-trainIndex, ]
y_train <- y[trainIndex]
y_test  <- y[-trainIndex]

# ===============================================================
# 7. Logistic Regression
# ===============================================================

log_model <- train(x = X_train, y = y_train,
                   method = "glm",
                   family = binomial(),
                   trControl = trainControl(method = "cv", number = 5,
                                            classProbs = TRUE,
                                            summaryFunction = twoClassSummary),
                   metric = "ROC")

log_model
log_pred_class <- predict(log_model, X_test)
confusionMatrix(log_pred_class, y_test)

# ===============================================================
# 8. Random Forest
# ===============================================================

rf_model <- train(x = X_train, y = y_train,
                  method = "ranger",
                  trControl = trainControl(method = "cv", number = 5,
                                           classProbs = TRUE,
                                           summaryFunction = twoClassSummary),
                  metric = "ROC",
                  tuneLength = 3,
                  importance = "impurity")

rf_model
rf_pred_class <- predict(rf_model, X_test)
confusionMatrix(rf_pred_class, y_test)

# ===============================================================
# 9. Gradient Boosting (GBM)
# ===============================================================

gbm_model <- train(x = X_train, y = y_train,
                   method = "gbm",
                   trControl = trainControl(method = "cv", number = 5,
                                            classProbs = TRUE,
                                            summaryFunction = twoClassSummary),
                   metric = "ROC",
                   verbose = FALSE,
                   tuneLength = 3)

gbm_model
gbm_pred_class <- predict(gbm_model, X_test)
confusionMatrix(gbm_pred_class, y_test)

# ===============================================================
# 10. Decision Tree (rpart)
# ===============================================================

dt_model <- train(x = X_train, y = y_train,
                  method = "rpart",
                  trControl = trainControl(method = "cv", number = 5,
                                           classProbs = TRUE,
                                           summaryFunction = twoClassSummary),
                  metric = "ROC")

dt_model
dt_pred_class <- predict(dt_model, X_test)
confusionMatrix(dt_pred_class, y_test)

# ===============================================================
# 11. Support Vector Machine (SVM)
# ===============================================================

svm_model <- train(x = X_train, y = y_train,
                   method = "svmRadial",
                   trControl = trainControl(method = "cv", number = 5,
                                            classProbs = TRUE,
                                            summaryFunction = twoClassSummary),
                   metric = "ROC",
                   tuneLength = 3)

svm_model
svm_pred_class <- predict(svm_model, X_test)
confusionMatrix(svm_pred_class, y_test)

# ===============================================================
# 12. ROC Curves for comparison
# ===============================================================

# Logistic
log_probs <- predict(log_model, X_test, type = "prob")[, "Yes"]
roc_log <- roc(y_test, log_probs)

# Random Forest
rf_probs <- predict(rf_model, X_test, type = "prob")[, "Yes"]
roc_rf <- roc(y_test, rf_probs)

# GBM
gbm_probs <- predict(gbm_model, X_test, type = "prob")[, "Yes"]
roc_gbm <- roc(y_test, gbm_probs)

# Decision Tree
dt_probs <- predict(dt_model, X_test, type = "prob")[, "Yes"]
roc_dt <- roc(y_test, dt_probs)

# SVM
svm_probs <- predict(svm_model, X_test, type = "prob")[, "Yes"]
roc_svm <- roc(y_test, svm_probs)

# Plot all ROC curves
plot(roc_log, col = "blue", main = "ROC Curves for Models")
lines(roc_rf, col = "green")
lines(roc_gbm, col = "red")
lines(roc_dt, col = "purple")
lines(roc_svm, col = "orange")
legend("bottomright", legend = c("Logistic", "Random Forest", "GBM", "Decision Tree", "SVM"),
       col = c("blue", "green", "red", "purple", "orange"), lwd = 2)

# ===============================================================
# 13. Feature Importance (Random Forest, Logistic and Gradient boosting)
# ===============================================================
## Step 1
varImp(log_model)

varImp(rf_model)

varImp(gbm_model)

## Step 2
model_results <- list("Random Forest" = rf_model,
                      "Gradient Boosting" = gbm_model,
                      "Decision Tree" = dt_model)

# Get variable importance
vi <- varImp(rf_model)$importance

# Convert to a simple data frame
vi_df <- data.frame(
  feature = rownames(vi),
  importance = vi$Overall
)

# Sort by importance descending
vi_df <- vi_df[order(-vi_df$importance), ]

# Take top 10 features
top10 <- vi_df[1:10, ]

# Print top 10
print(top10)

# Plot
ggplot(top10, aes(x = reorder(feature, importance), y = importance)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(title = "Random Forest Feature Importance", x = "", y = "Importance")


# Gradient boosting
vi <- varImp(gbm_model)$importance
vi_df <- data.frame(feature = rownames(vi),
                    importance = vi$Overall)

vi_df <- vi_df[order(-vi_df$importance), ]

top10 <- vi_df[1:10, ]

print(top10)

# Plot
ggplot(top10, aes(x = reorder(feature, importance), y = importance)) +
  geom_col(fill = "brown") +
  coord_flip() +
  labs(title = "Gradient Boost Feature Importance", x = "", y = "Importance")


## =========================================================================
# Generate insights
## =========================================================================
# Total patients
total_patients <- nrow(df)
cat("Total patients analyzed:", total_patients, "\n")

# Overall lung cancer rate
cancer_rate <- mean(df$lung_cancer == "Yes", na.rm = TRUE) * 100
cat(sprintf("Overall lung cancer rate: %.1f%%\n", cancer_rate))

# Heavy smokers (>20 pack-years)
heavy_smokers <- df[df$pack_years > 20, ]
heavy_rate <- mean(heavy_smokers$lung_cancer == "Yes") * 100
cat(sprintf("Heavy smokers (>20 pack-years) cancer rate: %.1f%%\n", heavy_rate))

# COPD patients
copd_patients <- df[df$copd_diagnosis == "Yes", ]
copd_rate <- mean(copd_patients$lung_cancer == "Yes") * 100
cat(sprintf("COPD patients cancer rate: %.1f%%\n", copd_rate))


# Test set ROC AUC for rf_model
# Get predicted probabilities for the positive class
rf_probs <- predict(rf_model, X_test, type = "prob")[, "Yes"]

# Compute ROC and AUC
roc_obj <- roc(y_test, rf_probs)
test_auc_1 <- auc(roc_obj)
cat(sprintf("Random Forest ROC AUC on test set: %.3f\n", test_auc_1))


# Test set ROC AUC for gbm
roc_gbm <- roc(y_test, gbm_probs)
test_auc_2 <- auc(roc_gbm)
cat(sprintf("Gradient Boost ROC AUC on test set: %.3f\n", test_auc_2))
# ===============================================================
# END OF ANALYSIS
# ===============================================================
