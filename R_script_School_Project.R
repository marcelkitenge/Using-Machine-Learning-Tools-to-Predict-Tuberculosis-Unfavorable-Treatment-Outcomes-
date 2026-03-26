# Load required libraries
library(e1071)
library(rpart)
library(pROC)
library(caret)
library(ggplot2)
library(ROCR)
library(smotefamily)

# Set seed
set.seed(123)

getwd("/Users/marcelkitenge/Documents/PGD Data Science UKZN/Applied Binary classification/Assignments/Solutions/")

# Load preprocessed data
data <- read.csv("/Users/marcelkitenge/Documents/PGD Data Science UKZN/Applied Binary classification/Assignments/Solutions/TB Data.csv", sep = ";")

# Drop unnecessary columns
data <- data[, !(names(data) %in% c(
  "TBTreatmentStartDate", "OutcomeDate", "TBOutcome", 
  "DateOfBirth", "MonthsOnTBTreatment", "diag_method", "AGE"
))]

# Convert target to factor
data$treatment_suc <- as.factor(data$treatment_suc)

# Split data into training and testing sets
trainIndex <- createDataPartition(data$treatment_suc, p = 0.8, list = FALSE)
train <- data[trainIndex, ]
test <- data[-trainIndex, ]

# Filter training data to complete cases
train <- train[complete.cases(train), ]

# Convert target to numeric for SMOTE
train$treatment_suc_num <- ifelse(train$treatment_suc == "Unfavorable", 1, 0)

# One-hot encode training predictors
X_train <- model.matrix(~ . - 1, data = train[, !names(train) %in% c("treatment_suc", "treatment_suc_num")])
X_train <- as.data.frame(X_train)
X_train <- X_train[, apply(X_train, 2, var) != 0]

# Apply SMOTE
smote_result <- SMOTE(X = X_train, target = train$treatment_suc_num, K = 5, dup_size = 3)
X_smote <- as.data.frame(smote_result$data)
treatment_labels <- factor(ifelse(X_smote$class == 1, "Unfavorable", "treat success"))
X_smote$class <- NULL
train_smote <- cbind(X_smote, treatment_suc = treatment_labels)

# Prepare test set
prepare_test_set <- function(test_data, train_columns, target_col = "treatment_suc") {
  test_data <- test_data[complete.cases(test_data), ]
  labels <- test_data[[target_col]]
  X_test <- model.matrix(~ . - 1, data = test_data[, !names(test_data) %in% target_col])
  X_test <- as.data.frame(X_test)
  
  missing_cols <- setdiff(train_columns, colnames(X_test))
  for (col in missing_cols) {
    X_test[[col]] <- 0
  }
  X_test <- X_test[, train_columns]
  X_test[[target_col]] <- labels
  return(X_test)
}

train_columns <- colnames(train_smote)[!colnames(train_smote) %in% "treatment_suc"]
X_test <- prepare_test_set(test, train_columns)

# Fit models on SMOTE-balanced training data
nb_model <- naiveBayes(treatment_suc ~ ., data = train_smote)
dt_model <- rpart(treatment_suc ~ ., data = train_smote, method = "class")
log_model <- glm(treatment_suc ~ ., data = train_smote, family = "binomial")
svm_model <- svm(treatment_suc ~ ., data = train_smote, probability = TRUE)

# Predict probabilities for Training Set
nb_probs_train <- predict(nb_model, train_smote, type = "raw")[, "Unfavorable"]
dt_probs_train <- predict(dt_model, train_smote, type = "prob")[, "Unfavorable"]
log_probs_train <- predict(log_model, train_smote, type = "response")

# Clean training set for SVM predictions
train_clean <- train_smote[complete.cases(train_smote), ]
svm_pred_train <- predict(svm_model, train_clean, probability = TRUE)
svm_probs_all_train <- attr(svm_pred_train, "probabilities")
svm_probs_train <- svm_probs_all_train[, "Unfavorable"]
aligned_labels_train <- train_smote$treatment_suc

# ROC curves for Training Set
nb_roc <- roc(train_smote$treatment_suc, nb_probs_train, levels = c("treat success", "Unfavorable"), positive = "Unfavorable")
dt_roc <- roc(train_smote$treatment_suc, dt_probs_train, levels = c("treat success", "Unfavorable"), positive = "Unfavorable")
log_roc <- roc(train_smote$treatment_suc, log_probs_train, levels = c("treat success", "Unfavorable"), positive = "Unfavorable")
svm_roc <- if (length(unique(aligned_labels_train)) < 2) NULL else roc(aligned_labels_train, svm_probs_train, levels = c("treat success", "Unfavorable"), positive = "Unfavorable")

# Compute AUC values
nb_auc <- auc(nb_roc)
dt_auc <- auc(dt_roc)
log_auc <- auc(log_roc)
svm_auc <- if (!is.null(svm_roc)) auc(svm_roc) else NA

# Plot ROC curves for Training Set
plot(nb_roc, col = "blue", main = "ROC Curves for Training Set (Positive = Unfavorable)", lwd = 2)
plot(dt_roc, col = "green", add = TRUE, lwd = 2)
plot(log_roc, col = "red", add = TRUE, lwd = 2)
if (!is.null(svm_roc)) plot(svm_roc, col = "purple", add = TRUE, lwd = 2)

legend("bottomright", legend = c(
  paste0("Naive Bayes (AUC = ", round(nb_auc, 3), ")"),
  paste0("Decision Tree (AUC = ", round(dt_auc, 3), ")"),
  paste0("Logistic Regression (AUC = ", round(log_auc, 3), ")"),
  if (!is.null(svm_roc)) paste0("SVM (AUC = ", round(svm_auc, 3), ")")
), col = c("blue", "green", "red", "purple")[1:length(na.omit(c(nb_auc, dt_auc, log_auc, svm_auc)))], lwd = 2)


# ROC curves for Test Set
nb_roc_test <- roc(X_test$treatment_suc, nb_probs, levels = c("treat success", "Unfavorable"), positive = "Unfavorable")
dt_roc_test <- roc(X_test$treatment_suc, dt_probs, levels = c("treat success", "Unfavorable"), positive = "Unfavorable")
log_roc_test <- roc(X_test$treatment_suc, log_probs, levels = c("treat success", "Unfavorable"), positive = "Unfavorable")
svm_roc_test <- if (length(unique(aligned_labels)) < 2) NULL else roc(aligned_labels, svm_probs, levels = c("treat success", "Unfavorable"), positive = "Unfavorable")

# Compute AUC values for Test Set
nb_auc_test <- auc(nb_roc_test)
dt_auc_test <- auc(dt_roc_test)
log_auc_test <- auc(log_roc_test)
svm_auc_test <- if (!is.null(svm_roc_test)) auc(svm_roc_test) else NA

# Plot ROC curves for Test Set
plot(nb_roc_test, col = "blue", main = "ROC Curves for Test Set (Positive = Unfavorable)", lwd = 2)
plot(dt_roc_test, col = "green", add = TRUE, lwd = 2)
plot(log_roc_test, col = "red", add = TRUE, lwd = 2)
if (!is.null(svm_roc_test)) plot(svm_roc_test, col = "purple", add = TRUE, lwd = 2)

legend("bottomright", legend = c(
  paste0("Naive Bayes (AUC = ", round(nb_auc_test, 3), ")"),
  paste0("Decision Tree (AUC = ", round(dt_auc_test, 3), ")"),
  paste0("Logistic Regression (AUC = ", round(log_auc_test, 3), ")"),
  if (!is.null(svm_roc_test)) paste0("SVM (AUC = ", round(svm_auc_test, 3), ")")
), col = c("blue", "green", "red", "purple")[1:length(na.omit(c(nb_auc_test, dt_auc_test, log_auc_test, svm_auc_test)))], lwd = 2)





# -----------------------------
# Confusion Matrices (Positive = Unfavorable

# Load required libraries
library(caret)
library(gridExtra)

# Function to extract TP, FP, FN, TN
extract_confusion_stats <- function(cm) {
  stats <- as.vector(cm$table)
  names(stats) <- c("TN", "FP", "FN", "TP")
  return(stats)
}

# Function to calculate F1-score
calculate_f1 <- function(cm) {
  precision <- cm$byClass["Pos Pred Value"]  # Precision = TP / (TP + FP)
  recall <- cm$byClass["Sensitivity"]        # Recall = TP / (TP + FN)
  f1_score <- ifelse((precision + recall) > 0, 2 * (precision * recall) / (precision + recall), NA)  # Handle zero cases
  return(round(f1_score, 3))
}

# Generate confusion matrices
models <- list(
  "Naive Bayes" = confusionMatrix(nb_train_pred, train_smote$treatment_suc, positive = "Unfavorable"),
  "Decision Tree" = confusionMatrix(dt_train_pred, train_smote$treatment_suc, positive = "Unfavorable"),
  "Logistic Regression" = confusionMatrix(log_train_pred, train_smote$treatment_suc, positive = "Unfavorable"),
  "SVM" = confusionMatrix(svm_train_pred, train_smote$treatment_suc, positive = "Unfavorable")
)

test_models <- list(
  "Naive Bayes" = confusionMatrix(nb_test_pred, X_test$treatment_suc, positive = "Unfavorable"),
  "Decision Tree" = confusionMatrix(dt_test_pred, X_test$treatment_suc, positive = "Unfavorable"),
  "Logistic Regression" = confusionMatrix(log_test_pred, X_test$treatment_suc, positive = "Unfavorable"),
  "SVM" = confusionMatrix(svm_test_pred, X_test$treatment_suc, positive = "Unfavorable")  # Fixed reference
)

# Create summary table
confusion_stats <- data.frame(
  Model = rep(names(models), each = 2),
  Dataset = rep(c("Train", "Test"), times = 4),
  Accuracy = round(c(sapply(models, function(cm) cm$overall["Accuracy"]), 
                     sapply(test_models, function(cm) cm$overall["Accuracy"])), 3),
  Sensitivity = round(c(sapply(models, function(cm) cm$byClass["Sensitivity"]),
                        sapply(test_models, function(cm) cm$byClass["Sensitivity"])), 3),
  Specificity = round(c(sapply(models, function(cm) cm$byClass["Specificity"]),
                        sapply(test_models, function(cm) cm$byClass["Specificity"])), 3),
  F1Score = c(sapply(models, calculate_f1), sapply(test_models, calculate_f1)),  # Compute F1-score
  TN = c(sapply(models, function(cm) extract_confusion_stats(cm)["TN"]),
         sapply(test_models, function(cm) extract_confusion_stats(cm)["TN"])),
  FP = c(sapply(models, function(cm) extract_confusion_stats(cm)["FP"]),
         sapply(test_models, function(cm) extract_confusion_stats(cm)["FP"])),
  FN = c(sapply(models, function(cm) extract_confusion_stats(cm)["FN"]),
         sapply(test_models, function(cm) extract_confusion_stats(cm)["FN"])),
  TP = c(sapply(models, function(cm) extract_confusion_stats(cm)["TP"]),
         sapply(test_models, function(cm) extract_confusion_stats(cm)["TP"]))
)

# Print confusion matrices
cat("\n--- Confusion Matrices for Training Set ---\n")
lapply(models, function(cm) print(cm$table))

cat("\n--- Confusion Matrices for Test Set ---\n")
lapply(test_models, function(cm) print(cm$table))

# Display summary table with updated measure
cat("\nSummary Metrics with F1-score and Confusion Statistics:\n")
print(confusion_stats)



# Load required libraries
library(ggplot2)

# Class balance before SMOTE
before_smote <- data.frame(
  Class = levels(train$treatment_suc),
  Count = as.numeric(table(train$treatment_suc))
)

# Class balance after SMOTE
after_smote <- data.frame(
  Class = levels(train_smote$treatment_suc),
  Count = as.numeric(table(train_smote$treatment_suc))
)

# Print class distributions
cat("\nClass Balance Before SMOTE:\n")
print(before_smote)

cat("\nClass Balance After SMOTE:\n")
print(after_smote)

# Plot class balance before SMOTE with labels
ggplot(before_smote, aes(x = Class, y = Count, fill = Class)) +
  geom_bar(stat = "identity") +
  geom_text(aes(label = Count), vjust = -0.5, size = 5) +  # Add data labels
  ggtitle("Class Balance Before SMOTE") +
  theme_minimal()

# Plot class balance after SMOTE with labels
ggplot(after_smote, aes(x = Class, y = Count, fill = Class)) +
  geom_bar(stat = "identity") +
  geom_text(aes(label = Count), vjust = -0.5, size = 5) +  # Add data labels
  ggtitle("Class Balance After SMOTE") +
  theme_minimal()


# Load required library
library(caret)

# Extract coefficients
log_coeff <- summary(log_model)$coefficients

# Convert to data frame for plotting
log_coeff_df <- data.frame(Feature = rownames(log_coeff), Importance = abs(log_coeff[, 1]))

# Plot feature importance
ggplot(log_coeff_df, aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "blue") +
  coord_flip() +
  ggtitle("Feature Importance in Logistic Regression") +
  theme_minimal()


# Load required library
library(rpart.plot)

# Plot the decision tree
rpart.plot(dt_model, type = 4, extra = 101, box.palette = "RdYlGn", shadow.col = "gray", nn = TRUE)



# Load required libraries
library(ggplot2)

# Convert predicted probabilities into a data frame
nb_prob_df <- data.frame(Class = factor(X_test$treatment_suc), Probability = nb_probs)

# Plot probability distributions
ggplot(nb_prob_df, aes(x = Probability, fill = Class)) +
  geom_density(alpha = 0.5) +
  ggtitle("Naïve Bayes Probability Density") +
  theme_minimal()


# Load required libraries
library(ggplot2)
library(caret)

# Create a data frame with predicted probabilities and actual class labels
log_calib_df <- data.frame(
  Predicted_Probability = log_probs,
  Actual_Class = factor(X_test$treatment_suc)
)

# Create calibration plot
ggplot(log_calib_df, aes(x = Predicted_Probability, fill = Actual_Class)) +
  geom_histogram(binwidth = 0.05, position = "dodge") +
  ggtitle("Calibration Plot for Logistic Regression") +
  xlab("Predicted Probability") +
  ylab("Frequency") +
  theme_minimal()

# Load required library
library(ggplot2)

# Convert SVM probabilities into a data frame
svm_confidence_df <- data.frame(
  Predicted_Class = factor(svm_pred_test),
  Confidence = svm_probs
)

# Load required library
library(ggplot2)

# Convert SVM probabilities into a data frame
svm_confidence_df <- data.frame(
  Predicted_Class = factor(svm_pred_test),
  Confidence = svm_probs
)

# Load required library
library(ggplot2)

# Ensure `svm_probs` and `svm_pred_test` exist
if (!exists("svm_probs") | !exists("svm_pred_test")) {
  stop("Error: 'svm_probs' or 'svm_pred_test' not found. Ensure SVM predictions were generated correctly.")
}

# Convert SVM probabilities into a data frame
svm_confidence_df <- data.frame(
  Predicted_Class = factor(svm_pred_test),
  Confidence = svm_probs
)

# Plot prediction confidence
ggplot(svm_confidence_df, aes(x = Predicted_Class, y = Confidence, fill = Predicted_Class)) +
  geom_bar(stat = "identity") +
  ggtitle("SVM Prediction Confidence") +
  ylab("Probability of Unfavorable Outcome") +
  xlab("Predicted Class") +
  theme_minimal()