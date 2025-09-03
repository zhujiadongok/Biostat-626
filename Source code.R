#install.packages(c("keras", "tensorflow", "caret", "nnet", "class", "readr", "dplyr"))

# Load packages
library(readr)
library(dplyr)
library(caret)
library(nnet)
library(class)
library(tensorflow)
library(keras)
#install_keras()  # install Python backend if not already installed

# Step 1: Preprocessing

# Visualization function (restore the 784-dimensional vector to a 28×28 grayscale image)
plot_image <- function(d_vec) {
  im = matrix(as.numeric(d_vec), nrow = 28, ncol = 28)
  image(1:28, 1:28, im[,nrow(im):1], col = gray((0:255)/255), axes = FALSE)
}

# Read training data
#train_data <- read_csv("D:/study/UMICH/Winter 25/Biostat 626/Midterm1/training.csv")
cat("Please select training.csv file...\n")
train_data <- read_csv(file.choose())

# Visualize the first 9 images
par(mfrow = c(3, 3))
sapply(1:9, function(i) plot_image(train_data[i, -1]))

# Split label and pixel
labels <- train_data[[1]]              # Column 1 is the label
images <- as.matrix(train_data[,-1])   # The remaining columns are pixel values

# Normalize pixel values
images <- images / 255

# Training/validation set split (80% and 20%)
set.seed(123)
index <- sample(1:nrow(images), size = 0.8 * nrow(images))

x_train <- images[index, ]
x_valid <- images[-index, ]

x_train_baseline <- x_train
y_train_baseline <- labels[index]
x_valid_baseline <- x_valid
y_valid_baseline <- labels[-index]

# Print dimension
cat("Training set image dimensions: ", dim(x_train), "\n")
cat("Validation set image dimensions: ", dim(x_valid), "\n")


# Step 2: Baseline Model (PCA + Multinomial Logistic Regression)

# PCA
pca_result <- prcomp(x_train_baseline, center = TRUE, scale. = FALSE)

# Limit the number of principal components (avoid too many parameters)
num_pc <- min(30, ncol(pca_result$x))
cat("Number of principal components:", num_pc, "\n")

# Training and validation sets after dimensionality reduction
x_train_pca <- pca_result$x[, 1:num_pc]
x_valid_pca <- predict(pca_result, newdata = x_valid_baseline)[, 1:num_pc]
train_df_pca <- data.frame(label = as.factor(y_train_baseline), x_train_pca)

# 5-fold cross validation
set.seed(123)
control <- trainControl(method = "cv", number = 5)
baseline_model <- caret::train(label ~ ., data = train_df_pca,
                        method = "multinom",
                        trControl = control,
                        trace = FALSE)

# Accuracy evaluation
pred_valid <- predict(baseline_model, newdata = data.frame(x_valid_pca))
accuracy <- mean(pred_valid == y_valid_baseline)

cat("Baseline Validation set accuracy: ", round(accuracy * 100, 2), "%\n")
cat("Baseline Validation set error rate: ", round((1 - accuracy) * 100, 2), "%\n")


# Step 3:  Final model (CNN)

# # CNN uses one-hot
labels_cat <- to_categorical(labels, num_classes = 10)
y_train <- labels_cat[index, ]
y_valid <- labels_cat[-index, ]

# Reshape to to [samples, 28, 28, 1]
x_train_cnn <- array_reshape(x_train, c(nrow(x_train), 28, 28, 1))
x_valid_cnn <- array_reshape(x_valid, c(nrow(x_valid), 28, 28, 1))

# Define CNN
cnn_model <- keras_model_sequential() %>%
  layer_conv_2d(filters = 32, kernel_size = c(3, 3), activation = "relu", input_shape = c(28, 28, 1)) %>%
  layer_max_pooling_2d(pool_size = c(2, 2)) %>%
  layer_conv_2d(filters = 64, kernel_size = c(3, 3), activation = "relu") %>%
  layer_max_pooling_2d(pool_size = c(2, 2)) %>%
  layer_flatten() %>%
  layer_dense(units = 128, activation = "relu") %>%
  layer_dropout(rate = 0.5) %>%
  layer_dense(units = 10, activation = "softmax")

# Compile
cnn_model %>% compile(
  loss = "categorical_crossentropy",
  optimizer = optimizer_adam(),
  metrics = c("accuracy")
)

# Train the model
history <- cnn_model %>% fit(
  x_train_cnn, y_train,
  epochs = 10,
  batch_size = 128,
  validation_data = list(x_valid_cnn, y_valid)
)

# Accuracy evaluation
score <- cnn_model %>% evaluate(x_valid_cnn, y_valid, verbose = 0)
cat("CNN Validation set accuracy ", round(score["accuracy"] * 100, 2), "%\n")
cat("CNN Validation set error rate", round((1 - score["accuracy"]) * 100, 2), "%\n")


# Step 4: Testing
#test_data <- read_csv("D:/study/UMICH/Winter 25/Biostat 626/Midterm1/test1.csv")
cat("Please select test1.csv file...\n")
test1_data <- read_csv(file.choose())
x_test1 <- as.matrix(test1_data) / 255
x_test1_cnn <- array_reshape(x_test1, c(nrow(x_test1), 28, 28, 1))
test1_probs <- cnn_model %>% predict(x_test1_cnn)
test1_pred_labels <- apply(test1_probs, 1, which.max) - 1

write.table(test1_pred_labels, file = "D:/study/UMICH/Winter 25/Biostat 626/Midterm1/test1_pred.txt", row.names = FALSE, col.names = FALSE)


