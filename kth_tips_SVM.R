# =======================
# Instalação de pacotes
# =======================
library(EBImage)
library(e1071)
library(caret)
library(ggplot2)
library(parallel)

# ======================
# Função para aumentar a quantidade de imagens
# ======================

augment_texture <- function(img) {
  aug_img <- rotate(img, 180)
  return(list(aug_img))
}

# =======================
# Função LBP sem wvtool
# =======================
extract_lbp <- function(img) {
  img_gray <- channel(img, "gray")
  img_resize <- resize(img_gray, 32, 32)
  mat <- as.matrix(img_resize)
  
  nr <- nrow(mat)
  nc <- ncol(mat)
  lbp_hist <- numeric(256)
  
  for (i in 2:(nr - 1)) {
    for (j in 2:(nc - 1)) {
      c <- mat[i, j]
      code <- (mat[i-1, j-1] >= c) * 1 +
        (mat[i-1, j]   >= c) * 2 +
        (mat[i-1, j+1] >= c) * 4 +
        (mat[i, j+1]   >= c) * 8 +
        (mat[i+1, j+1] >= c) * 16 +
        (mat[i+1, j]   >= c) * 32 +
        (mat[i+1, j-1] >= c) * 64 +
        (mat[i, j-1]   >= c) * 128
      lbp_hist[code + 1] <- lbp_hist[code + 1] + 1
    }
  }
  
  lbp_hist <- lbp_hist / sum(lbp_hist)
  return(lbp_hist)
}

# =======================
# Caminhos e classes
# =======================
BASE_PATH <- "~/Projetos/1VA_CPAD/kth_tips_col_200x200/KTH_TIPS"
classes <- list.dirs(BASE_PATH, full.names = FALSE, recursive = FALSE)

feature_list <- list()
label_list <- c()

# =======================
# Extração das características
# =======================
n_cores <- detectCores() - 1

for (class_name in classes) {
  cat("Extraindo texturas de:", class_name, "\n")
  
  img_files <- list.files(file.path(BASE_PATH, class_name), full.names = TRUE)
  img_files <- head(img_files, 10)
  
  features_class <- mclapply(img_files, function(img_path) {
    img <- tryCatch(readImage(img_path), error = function(e) NULL)
    if (!is.null(img)) {
      features <- extract_lbp(img)
      return(features)
    } else {
      return(NULL)
    }
  }, mc.cores = n_cores)
  
  features_class <- Filter(Negate(is.null), unlist(features_class, recursive = FALSE))
  feature_list <- append(feature_list, features_class)
  label_list <- c(label_list, rep(class_name, length(features_class)))
}

table(df$label)

# =======================
# Montagem do data frame
# =======================

df <- data.frame()
df <- as.data.frame(do.call(rbind, feature_list))
colnames(df) <- paste0("f", seq_len(ncol(df)))
df$label <- as.factor(label_list)

# =======================
# Treino e teste
# =======================
set.seed(123)

train_index <- createDataPartition(df$label, p = 0.7, list = FALSE)
train_data <- df[train_index, ]
test_data <- df[-train_index, ]

# =======================
# Treinamento do SVM
# =======================
model <- svm(label ~ ., data = train_data, kernel = "radial", cost = 10, gamma = 0.001)
prediction <- predict(model, newdata = test_data)

confusion <- confusionMatrix(prediction, test_data$label)
print(confusion)

# =======================
# Ajuste de hiperparâmetros
# =======================
set.seed(123)

tune_result <- tune.svm(
  label ~ ., data = train_data, kernel = "radial",
  cost = c(0.1, 1, 10, 100, 1000),
  gamma = c(0.0001, 0.001, 0.01, 0.1, 1)
)

summary(tune_result)

# =======================
# TESTE COM DUAS CLASSES
# =======================

df_all <- read.csv("~/Projetos/1VA_CPAD/dataset_lbp.csv")

classes_duas <- c("aluminium_foil", "sandpaper")
df_duas <- subset(df_all, label %in% classes_duas)

df_duas$label <- as.factor(df_duas$label)

cat("Distribuição das duas classes:\n")
print(table(df_duas$label))

set.seed(123)
train_index <- createDataPartition(df_duas$label, p = 0.7, list = FALSE)
train_data <- df_duas[train_index, ]
test_data <- df_duas[-train_index, ]

model_duas <- svm(label ~ ., data = train_data, kernel = "radial", cost = 10, gamma = 0.001)
prediction_duas <- predict(model_duas, newdata = test_data)

confusion_duas <- confusionMatrix(prediction_duas, test_data$label)
print(confusion_duas)


