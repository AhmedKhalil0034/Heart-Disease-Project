install.packages("cluster")
install.packages("factoextra")
install.packages("corrplot")
install.packages("dbscan")
install.packages("ggplot2")
install.packages("clusterCrit")
install.packages("dendextend")
install.packages("mclust")



# Data Acquisition & Cleaning
data <- read.table("Heartdiseas.txt", sep = ",", header = TRUE)
names(data)
head(data)
str(data)
summary(data)
data<-data[-1]
head(data)
colSums(is.na(data))
data<-na.omit(data)
colSums(is.na(data))
sum(duplicated(data))
data <- data[!duplicated(data), ]
sum(duplicated(data))
data$sex <- as.factor(data$sex)
data$cp <- as.factor(data$cp)
data$fbs <- as.factor(data$fbs)
data$exang <- as.factor(data$exang)
str(data)
numeric_cols <- c("age", "trestbps", "chol", "thalach", "oldpeak")
data_numeric <- data[, numeric_cols]
boxplot(data_numeric, main = "Before Handling Outliers")
handle_outliers_iqr <- function(x) {
  Q1 <- quantile(x, 0.25)
  Q3 <- quantile(x, 0.75)
  IQR <- Q3 - Q1
  lower <- Q1 - 1.5 * IQR
  upper <- Q3 + 1.5 * IQR
  x[x < lower] <- lower
  x[x > upper] <- upper
  return(x)
}
count_outliers_iqr <- function(x) {
  Q1 <- quantile(x, 0.25)
  Q3 <- quantile(x, 0.75)
  IQR <- Q3 - Q1
  lower <- Q1 - 1.5 * IQR
  upper <- Q3 + 1.5 * IQR
  sum(x < lower | x > upper)
}
outliers_before <- sapply(data[, numeric_cols], count_outliers_iqr)
data[, numeric_cols] <- lapply(data[, numeric_cols], handle_outliers_iqr)
outliers_after <- sapply(data[, numeric_cols], count_outliers_iqr)
outlier_summary <- data.frame(Feature = numeric_cols,Outliers_Before = outliers_before,Outliers_After = outliers_after)
print(outlier_summary)
boxplot(data[, numeric_cols], main = "After Handling Outliers")



#Feature Engineering & Preprocessing
#make age groups
data$AgeGroup <- "Senior" # Default
data$AgeGroup[data$age < 60] <- "Middle_Aged"
data$AgeGroup[data$age < 40] <- "Young"
data$AgeGroup <- as.factor(data$AgeGroup)
#Blood pressure categories
data$BPCategory <- "High_BP"
data$BPCategory[data$trestbps < 130] <- "Elevated"
data$BPCategory[data$trestbps < 120] <- "Normal"
data$BPCategory <- as.factor(data$BPCategory)
#creating a subset of numeric columns
clustering_data <- data[, numeric_cols]
#Scaling
data_scaled <- scale(clustering_data)
summary(data_scaled)
data_scaled_df <- as.data.frame(data_scaled)

# kmeans clustering 
library("cluster")
library("factoextra")
# find the best k for all features 
fviz_nbclust(data_scaled,kmeans,method="wss")
fviz_nbclust(data_scaled,kmeans,method="silhouette")
wss_values <- numeric()
#   i did it manually for  all features 
for (k in 1:10) {
  km <- kmeans(data_scaled, centers = k, nstart = 25)
  wss_values[k] <- km$tot.withinss
}
wss_values   
plot(1:10, wss_values,
     type = "b",
     pch = 19,
     xlab = "Number of Clusters ",
     ylab = "Total Within-Cluster Sum of Squares (WSS)",
     main = "Elbow Method Using WSS")
#  the best k = 2 for all numeric features
kc <- kmeans(data_scaled, centers = 2 , nstart = 25,
             iter.max = 100 )
kc
fviz_cluster(kc, data = data_scaled)
# Total sum of squares
tss<-kc$totss

# Between-cluster sum of squares
bss <-kc$betweenss

# Ratio BSS/TSS
ratio <- bss / tss
tss
bss 
ratio # 25.13 %

# draw clusters 
fviz_cluster(kc, data = data_scaled)
# find optimal k with removing some features 
data1 <- data[, c("thalach","restecg")]
data_scaled1 <- scale(data1)
fviz_nbclust(data_scaled1, kmeans, method = "wss")
fviz_nbclust(data_scaled1, kmeans, method = "silhouette")
kc1 <- kmeans(data_scaled1, centers = 4, nstart = 25, iter.max = 100)
fviz_cluster(kc1, data = data_scaled1)
# Total sum of squares
tss<-kc1$totss
# Between-cluster sum of squares
bss <-kc1$betweenss
# Ratio BSS/TSS
ratio <- bss / tss
tss
bss 
ratio # 83.4 % 
# Subset 2
data2 <- data[, c("age", "chol", "thalach")]
data_scaled2 <- scale(data2)
fviz_nbclust(data_scaled2, kmeans, method = "wss")
fviz_nbclust(data_scaled2, kmeans, method = "silhouette")
kc2 <- kmeans(data_scaled2, centers = 3,nstart = 25, iter.max = 100)
fviz_cluster(kc2, data = data_scaled2)
# Total sum of squares
tss<-kc2$totss
# Between-cluster sum of squares
bss <-kc2$betweenss
# Ratio BSS/TSS
ratio <- bss / tss
tss
bss 
ratio # 48.6% 
# Subset 3
data3 <- data[, c("age", "oldpeak", "chol")]
data_scaled3 <- scale(data3)
fviz_nbclust(data_scaled3, kmeans, method = "wss")
fviz_nbclust(data_scaled3, kmeans, method = "silhouette")
kc3 <- kmeans(data_scaled3, centers = 3,nstart = 25, iter.max = 100)
fviz_cluster(kc3, data = data_scaled3)
# Total sum of squares
tss<-kc3$totss
# Between-cluster sum of squares
bss <-kc3$betweenss

# Ratio BSS/TSS
ratio <- bss / tss
tss
bss 
ratio # 46.8%



# DBSCAN

library(dbscan)
library(ggplot2)
# DBSCAN All Features Model (All Features)
# find best eps and min points it is 5 feature the minpoints= 2 * number of features
kNNdistplot(data_scaled_df, k =10)
abline(h = 2, col = "red") 
db_base <- dbscan(data_scaled_df, eps = 2, minPts = 10)
# Visualization 
pca_results_base <- prcomp(data_scaled_df, scale. = FALSE)
pca_data_base <- as.data.frame(pca_results_base$x[, 1:2])
pca_data_base$DBSCAN_Cluster <- as.factor(db_base$cluster)
plot_dbscan_base <- ggplot(pca_data_base, aes(x = PC1, y = PC2, color = DBSCAN_Cluster)) +
  geom_point(alpha = 0.8, size = 3) +
  scale_color_manual(values = c("0" = "gray50", "1" = "blue")) +
  labs(title = "All Features Model: DBSCAN Clustering ",
       subtitle = "All Features", color = "Cluster ID") +
  theme_minimal()
print(plot_dbscan_base)
print(table(db_base$cluster))
# DBSCAN Model 1: Subsetting Features (thalach, restecg)
# find best eps and min points it is 2 feature the minpoints= 2 * number of features
kNNdistplot(data_scaled1, k =4)
abline(h = 0.25, col = "red") 
db1 <- dbscan(data_scaled1, eps = 0.25, minPts = 4)
# Visualization 
plot_data1 <- data[, c("thalach", "restecg")]
plot_data1$DBSCAN_Cluster <- as.factor(db1$cluster)
plot_dbscan1 <- ggplot(plot_data1, aes(x = thalach, y = restecg, color = as.factor(DBSCAN_Cluster))) +
  geom_point(alpha = 0.8, size = 3) +
  scale_color_manual(values = c("0" = "gray50", "1" = "blue", "2" = "green", "3" = "orange")) +
  labs(title = "Model 1: DBSCAN Clustering (thalach vs. restecg)",
       subtitle = "3 distinct clusters detected", color = "Cluster ID") +
  theme_minimal()
print(plot_dbscan1)
print(table(db1$cluster))
print("Results show 3 clusters and 10 noise points.")
# DBSCAN Model 2: Subsetting Features (age, chol, thalach)
# find best eps and min points it is 3 feature the minpoints= 2 * number of features
kNNdistplot(data_scaled2, k =6)
abline(h = 1, col = "red") 
db2 <- dbscan(data_scaled2, eps = 1, minPts = 6)
# Visualization
pca_2 <- prcomp(data_scaled2, scale. = FALSE)
pca_data_2 <- as.data.frame(pca_2$x[, 1:2])
pca_data_2$DBSCAN_Cluster <- as.factor(db2$cluster)
plot_dbscan2 <- ggplot(pca_data_2, aes(x = PC1, y = PC2, color = as.factor(DBSCAN_Cluster))) +
  geom_point(alpha = 0.8, size = 3) +
  scale_color_manual(values = c("0" = "gray50", "1" = "blue")) +
  labs(title = "Model 2: DBSCAN Clustering (age, chol, thalach)", color = "Cluster ID") +
  theme_minimal()
print(plot_dbscan2)
print(table(db2$cluster))
print("Results show 1 cluster and 1 noise point")
# DBSCAN Model 3: Subsetting Features (age, oldpeak, chol)
# find best eps and min points it is 3 feature the minpoints= 2 * number of features
kNNdistplot(data_scaled3, k =6)
abline(h = 1.1, col = "red") 
db3 <- dbscan(data_scaled3, eps = 1.1, minPts = 6)
# Visualization 
pca_3 <- prcomp(data_scaled3, scale. = FALSE)
pca_data_3 <- as.data.frame(pca_3$x[, 1:2])
pca_data_3$DBSCAN_Cluster <- as.factor(db3$cluster)
plot_dbscan3 <- ggplot(pca_data_3, aes(x = PC1, y = PC2, color = as.factor(DBSCAN_Cluster))) +
  geom_point(alpha = 0.8, size = 3) +
  scale_color_manual(values = c("0" = "gray50", "1" = "blue")) +
  labs(title = "Model 3: DBSCAN Clustering (age, oldpeak, chol)", color = "Cluster ID") +
  theme_minimal()
print(plot_dbscan3)
print(table(db3$cluster))
print("Results show 1 cluster and 4 noise points.")
# Create a table for comparison
comparison_df <- data.frame(
  Model = c("A (Baseline)", "B (thalach, restecg)", "C (age, chol, thalach)", "D (age, oldpeak, chol)"),
  Features = c("All 5 Numeric", "thalach, restecg", "age, chol, thalach", "age, oldpeak, chol"),
  Eps = c(2.0, 0.25, 1, 1.1),
  MinPts = c(10, 4, 6, 6),
  Num_Clusters = c(length(table(db_base$cluster)) - 1,
                   length(table(db1$cluster)) - 1,
                   length(table(db2$cluster)) - 1,
                   length(table(db3$cluster)) - 1),
  Noise_Points = c(table(db_base$cluster)["0"],
                   table(db1$cluster)["0"],
                   table(db2$cluster)["0"],
                   table(db3$cluster)["0"]),
  Key_Finding = c("Single large cluster (low separation).",
                  "Excellent separation: 3 distinct clusters found.",
                  "Poor separation: Almost all points in 1 cluster.",
                  "Poor separation: Single large cluster.")
)
print(comparison_df)
print("The most influential features for DBSCAN clustering are thalach and restecg (Model B).")
print("This combination produced 3 distinct clusters, showing clear density separation.")
print("Models including age and chol failed to separate the data, resulting in one dominant cluster.")



# HIERARCHICAL CLUSTERING

library(cluster)
library(factoextra)
library(dendextend)
# 1. All Features
# Using the scaled data from your previous analysis
data_scaled <- scale(data[, sapply(data, is.numeric)])
dist_matrix <- dist(data_scaled, method = "euclidean")
hc_complete <- hclust(dist_matrix, method = "complete")
hc_average <- hclust(dist_matrix, method = "average")
hc_single <- hclust(dist_matrix, method = "single")
hc_ward <- hclust(dist_matrix, method = "ward.D2")
par(mfrow = c(2, 2))
plot(hc_complete, main = "Complete Linkage", xlab = "", sub = "", cex = 0.6)
plot(hc_average, main = "Average Linkage", xlab = "", sub = "", cex = 0.6)
plot(hc_single, main = "Single Linkage", xlab = "", sub = "", cex = 0.6)
plot(hc_ward, main = "Ward's Method", xlab = "", sub = "", cex = 0.6)
par(mfrow = c(1, 1))
fviz_dend(hc_ward, k = 2, cex = 0.5,main = "Hierarchical Clustering Dendrogram (Ward's Method)",color_labels_by_k = TRUE,rect = TRUE)
# Cut tree to get clusters (k=2 based on your kmeans analysis)
hc_clusters <- cutree(hc_ward, k = 2)
table(hc_clusters)
# Visualize clusters
fviz_cluster(list(data = data_scaled, cluster = hc_clusters),main = "Hierarchical Clustering - All Features (k=2)")
# 2. Subset 1: restecg, fbs, cp, thalach, exang
data1_numeric <- data.frame(
  restecg = as.numeric(data$restecg),
  fbs = as.numeric(data$fbs),
  cp = as.numeric(data$cp),
  thalach = data$thalach,
  exang = as.numeric(data$exang)
)
data_scaled1 <- scale(data1_numeric)
dist_matrix1 <- dist(data_scaled1, method = "euclidean")
hc_ward1 <- hclust(dist_matrix1, method = "ward.D2")
fviz_dend(hc_ward1, k = 2, cex = 0.5,main = "Hierarchical Clustering - Subset 1", color_labels_by_k = TRUE, rect = TRUE)
hc_clusters1 <- cutree(hc_ward1, k = 2)
fviz_cluster(list(data = data_scaled1, cluster = hc_clusters1),  main = "Hierarchical Clustering - Subset 1 (k=2)")
# 3. Subset 2: age, fbs, chol, thalach
data2_numeric <- data.frame(
  age = data$age,
  fbs = as.numeric(data$fbs),
  chol = data$chol,
  thalach = data$thalach
)
data_scaled2 <- scale(data2_numeric)
dist_matrix2 <- dist(data_scaled2, method = "euclidean")
hc_ward2 <- hclust(dist_matrix2, method = "ward.D2")
fviz_dend(hc_ward2, k = 2, cex = 0.5,main = "Hierarchical Clustering - Subset 2",color_labels_by_k = TRUE, rect = TRUE)
hc_clusters2 <- cutree(hc_ward2, k = 2)
fviz_cluster(list(data = data_scaled2, cluster = hc_clusters2), main = "Hierarchical Clustering - Subset 2 (k=2)")
# 4. Subset 3: age, oldpeak, chol, slope
data_scaled3 <- scale(data[, c("age", "oldpeak", "chol", "slope")])
dist_matrix3 <- dist(data_scaled3, method = "euclidean")
hc_ward3 <- hclust(dist_matrix3, method = "ward.D2")
fviz_dend(hc_ward3, k = 2, cex = 0.5,main = "Hierarchical Clustering - Subset 3",color_labels_by_k = TRUE, rect = TRUE)
hc_clusters3 <- cutree(hc_ward3, k = 2)
fviz_cluster(list(data = data_scaled3, cluster = hc_clusters3),main = "Hierarchical Clustering - Subset 3 (k=2)")
# 5. Subset 4: oldpeak, chol, slope
data_scaled4 <- scale(data[, c("oldpeak", "chol", "slope")])
dist_matrix4 <- dist(data_scaled4, method = "euclidean")
hc_ward4 <- hclust(dist_matrix4, method = "ward.D2")
fviz_dend(hc_ward4, k = 2, cex = 0.5, main = "Hierarchical Clustering - Subset 4", color_labels_by_k = TRUE, rect = TRUE)
hc_clusters4 <- cutree(hc_ward4, k = 2)
fviz_cluster(list(data = data_scaled4, cluster = hc_clusters4), main = "Hierarchical Clustering - Subset 4 (k=2)")
# Calculate silhouette scores for comparison
library(cluster)
# For Hierarchical
#sil_hc <- silhouette(hc_result, dist(data_scaled4))
#cat("Hierarchical Average Silhouette Width:", mean(sil_hc[, 3]), "\n")
#---------------------------------------
#sara task
#Implement GMM clustering using mclust.
library(mclust)

data_gmm <- data_scaled   
gmm_model <- Mclust(data_gmm)
# GMM automatically selected the optimal model and number of clusters using BIC
summary(gmm_model) # Best covariance model is => VEV
print("number of clusters: ")
gmm_model$G 

# Assign GMM cluster labels
clusters_gmm <- gmm_model$classification
print("GMM Cluster Sizes:")
print(table(clusters_gmm))

# Add GMM clusters to dataset
data$GMM_Cluster <- clusters_gmm

# Cluster-wise feature means
cluster_means_gmm <- aggregate(data_gmm,by = list(Cluster = clusters_gmm),FUN = mean)

print("Mean values of features per GMM cluster:")
print(cluster_means_gmm)

#Visualizations
plot(gmm_model, what = "classification")
plot(gmm_model, what = "BIC")
 
#Compare GMM results with K-Means, Hierarchical, and DBSCAN.
# KMeans
kmeans_clusters <- kc$cluster

# Hierarchical
hc_cluster<- hc_clusters

# DBSCAN
dbscan_clusters <- db_base$cluster

# GMM
gmm_clusters <- clusters_gmm
#K-Means Silhouette
sil_kmeans <- silhouette(kmeans_clusters, dist(data_scaled))
mean_sil_kmeans <- mean(sil_kmeans[, 3])
print(paste("K-Means Silhouette Score:", round(mean_sil_kmeans, 3)))

#Hierarchical Silhouette
sil_hc <- silhouette(hc_clusters, dist(data_scaled))
mean_sil_hc <- mean(sil_hc[, 3])
print(paste("Hierarchical Silhouette Score:", round(mean_sil_hc, 3)))

#DBSCAN Silhouette

sil_db <- silhouette(dbscan_clusters,dist(data_scaled))
mean_sil_db <- mean(sil_db[, 3])
print(paste("DBSCAN Silhouette Score:", round(mean_sil_db, 3)))

#GMM Silhouette
sil_gmm <- silhouette(gmm_clusters, dist(data_scaled))
mean_sil_gmm <- mean(sil_gmm[, 3])
print(paste("GMM Silhouette Score:", round(mean_sil_gmm, 3)))

#Silhouette Scores
silhouette_comparison <- data.frame(
  Model = c("K-Means", "Hierarchical", "GMM", "DBSCAN"),
  Silhouette_Score = c(
    mean_sil_kmeans,
    mean_sil_hc,
    mean_sil_gmm,
    mean_sil_db
  )
)
print("Silhouette Score Comparison:")
print(silhouette_comparison)

#Clusters (Cluster Size)
cluster_sizes <- data.frame(
  Algorithm = c("K-Means", "Hierarchical", "DBSCAN", "GMM"),
  Num_Clusters = c(
    length(unique(kmeans_clusters)),
    length(unique(hc_cluster)),
    length(unique(dbscan_clusters[dbscan_clusters != 0])), #without noise 
    length(unique(gmm_clusters))
  ),
  Cluster_Sizes = c(
    paste(table(kmeans_clusters), collapse = ", "),
    paste(table(hc_cluster), collapse = ", "),
    paste(table(dbscan_clusters[dbscan_clusters != 0]), collapse = ", "),
    paste(table(gmm_clusters), collapse = ", ")
  )
)

cluster_sizes

#end--------------------------------------


# Gwargios Task

library(cluster)
library(corrplot)

# 1
# Visualize correlations between all features ( CORRELATION HEATMAP )
cat("\n\n======================================\n")
cat("CORRELATION HEATMAP\n")
cat("======================================\n")
# Prepare data (first 12 features only, exclude cluster columns)
data_for_cor <- data[, 1:12]
# Calculate correlation matrix
data_for_cor[] <- lapply(data_for_cor, function(x) as.numeric(as.character(x)))
cor_matrix <- cor(data_for_cor)
# Create correlation heatmap
corrplot(cor_matrix, method = "color", type = "upper",
         addCoef.col = "black",
         tl.col = "black", tl.srt = 45,
         title = "Feature Correlation Heatmap",
         mar = c(0, 0, 2, 0))



# 2
# Visualize distribution of each feature across clusters
print("\n\n======================================\n")
print("BOXPLOTS BY CLUSTER\n")
print("======================================\n")
kc <- kmeans(data_scaled, centers = 3, nstart = 25)
data$KMeans_Cluster <- kc$cluster 
# Create boxplots for all 12 features
par(mfrow = c(3, 4), mar = c(3, 3, 2, 1))
for(i in 1:12) {
  boxplot(data[, i] ~ data$KMeans_Cluster,
          main = colnames(data)[i],
          xlab = "Cluster", ylab = colnames(data)[i],
          col = c("lightblue", "lightgreen", "lightcoral"))
}
par(mfrow = c(1, 1))
print("\nCreated 12 boxplots showing feature distributions by cluster\n")



# 3
# Test clustering with different feature combinations
print("\n\n======================================\n")
print("FEATURE IMPACT ANALYSIS\n")
print("======================================\n")

# Cardiovascular features
cardio_features <- data_scaled[, c("trestbps", "chol", "thalach")]
kmeans_cardio <- kmeans(cardio_features, centers = 3, nstart = 25)
sil_cardio <- silhouette(kmeans_cardio$cluster, dist(cardio_features))
avg_sil_cardio <- mean(sil_cardio[, 3])

# Clinical features
clinical_features <- data_scaled[, c("oldpeak", "age", "chol", "thalach")] 
kmeans_clinical <- kmeans(clinical_features, centers = 3, nstart = 25)
sil_clinical <- silhouette(kmeans_clinical$cluster, dist(clinical_features))
avg_sil_clinical <- mean(sil_clinical[, 3])

# Demographics
demo_features <- data_scaled[, c("age", "trestbps")]  
kmeans_demo <- kmeans(demo_features, centers = 3, nstart = 25)
sil_demo <- silhouette(kmeans_demo$cluster, dist(demo_features))
avg_sil_demo <- mean(sil_demo[, 3])

# Engineered features
engineered_features <- data_scaled[, c("chol", "thalach", "oldpeak", "age", "trestbps")]  
kmeans_engineered <- kmeans(engineered_features, centers = 3, nstart = 25)
sil_engineered <- silhouette(kmeans_engineered$cluster, dist(engineered_features))
avg_sil_engineered <- mean(sil_engineered[, 3])

# 4
# Baseline clustering using all features
kmeans_all <- kmeans(data_scaled, centers = 3, nstart = 25)
sil_all <- silhouette(kmeans_all$cluster, dist(data_scaled))
baseline_sil <- mean(sil_all[, 3])                         
# feature comparison table
feature_comparison <- data.frame(
  Feature_Set = c("All Features (12)", "Cardiovascular (3)", "Clinical (4)",
                  "Demographics (2)", "Engineered (5)"),
  Num_Features = c(12, 3, 4, 2, 5),
  Silhouette = round(c(baseline_sil, avg_sil_cardio, avg_sil_clinical,
                       avg_sil_demo, avg_sil_engineered), 3)
)
print(feature_comparison)



# 5
# Test impact of removing each feature one at a time
print("\n\n======================================\n")
print("FEATURE REMOVAL IMPACT\n")
print("======================================\n")

# Create results table
feature_impact <- data.frame(
  Removed_Feature = character(),
  Silhouette_Score = numeric(),
  Impact = numeric(),
  stringsAsFactors = FALSE
)

# Test removing each feature
print("\nTesting impact of removing each feature...\n")
for(i in 1:12) {
  temp_data <- data_scaled[, -i]
  temp_kmeans <- kmeans(temp_data, centers = 3, nstart = 25)
  temp_sil <- silhouette(temp_kmeans$cluster, dist(temp_data))
  avg_temp_sil <- mean(temp_sil[, 3])
  feature_impact <- rbind(feature_impact,data.frame(Removed_Feature = colnames(data)[i],Silhouette_Score = round(avg_temp_sil, 3),Impact = round(avg_temp_sil - baseline_sil, 3)))
}

# Sort by impact
feature_impact <- feature_impact[order(feature_impact$Impact, decreasing = TRUE), ]

print("\n=== Feature Importance Table ===\n")
print("(Positive Impact = clustering improves when removed = less important)\n")
print("(Negative Impact = clustering worsens when removed = more important)\n\n")
print(feature_impact)

# Identify most and least important features
most_important_idx <- which.min(feature_impact$Impact)
least_important_idx <- which.max(feature_impact$Impact)

print("\n--- Summary ---\n")
print(paste("Most Important Feature:", feature_impact$Removed_Feature[most_important_idx],
          "(Impact:", feature_impact$Impact[most_important_idx], ")\n"))
print(paste("Least Important Feature:", feature_impact$Removed_Feature[least_important_idx],
          "(Impact:", feature_impact$Impact[least_important_idx], ")\n"))


print("\n\n======================================\n")
print("FEATURE SET COMPARISON\n")
print("======================================\n")

feature_comparison <- data.frame(
  Feature_Set = c("All Features (12)", "Cardiovascular (3)", "Clinical (4)", "Demographics (2)"),
  Num_Features = c(12, 3, 4, 2),
  Silhouette = round(c(baseline_sil, avg_sil_cardio, avg_sil_clinical, avg_sil_demo), 3)
)

print(feature_comparison)

print("\n--- Analysis ---\n")
best_subset_idx <- which.max(feature_comparison$Silhouette)
print(paste("Best Feature Set:", feature_comparison$Feature_Set[best_subset_idx], "\n"))
print(paste("Best Silhouette Score:", feature_comparison$Silhouette[best_subset_idx], "\n"))


# 6
# Visualize clustering results for different feature subsets
print("\n\n======================================\n")
print("FEATURE SUBSET VISUALIZATIONS\n")
print("======================================\n")
par(mfrow = c(1, 3), mar = c(4, 4, 3, 1))

# Plot 1: Cardiovascular features
plot(cardio_features[, 2], cardio_features[, 3],
     col = kmeans_cardio$cluster, pch = 19,
     xlab = "Cholesterol (scaled)", ylab = "Max Heart Rate (scaled)",
     main = paste0("Cardiovascular\nSil: ", round(avg_sil_cardio, 2)))
legend("topright", legend = paste("C", 1:3), col = 1:3, pch = 19, cex = 0.7)

# Plot 2: Clinical features
plot(clinical_features[, 3], clinical_features[, 4],
     col = kmeans_clinical$cluster, pch = 19,
     xlab = "ST Depression (scaled)", ylab = "Slope (scaled)",
     main = paste0("Clinical Indicators\nSil: ", round(avg_sil_clinical, 2)))
legend("topright", legend = paste("C", 1:3), col = 1:3, pch = 19, cex = 0.7)

# Plot 3: Demographics
plot(demo_features[, 1], demo_features[, 2],
     col = kmeans_demo$cluster, pch = 19,
     xlab = "Age (scaled)", ylab = "Sex (scaled)",
     main = paste0("Demographics\nSil: ", round(avg_sil_demo, 2)))
legend("topright", legend = paste("C", 1:3), col = 1:3, pch = 19, cex = 0.7)

par(mfrow = c(1, 1))
print("\nCreated 3 scatter plots for different feature subsets\n")


#7
# Explore relationships between variables within each cluster
print("\n\n======================================\n")
print("WITHIN-CLUSTER RELATIONSHIPS\n")
print("======================================\n")
par(mfrow = c(2, 3), mar = c(4, 4, 3, 1))

# Plot 1: Age vs Max Heart Rate
plot(data$age, data$thalach, col = data$KMeans_Cluster, pch = 19,
     xlab = "Age", ylab = "Max Heart Rate",
     main = "Age vs Max Heart Rate")
legend("topright", legend = paste("Cluster", 1:3), col = 1:3, pch = 19, cex = 0.7)

# Plot 2: Cholesterol vs Resting BP
plot(data$chol, data$trestbps, col = data$KMeans_Cluster, pch = 19,
     xlab = "Cholesterol", ylab = "Resting BP",
     main = "Cholesterol vs Resting BP")
legend("topright", legend = paste("Cluster", 1:3), col = 1:3, pch = 19, cex = 0.7)

# Plot 3: ST Depression vs Chest Pain
plot(data$oldpeak, data$cp, col = data$KMeans_Cluster, pch = 19,
     xlab = "ST Depression", ylab = "Chest Pain Type",
     main = "ST Depression vs Chest Pain")
legend("topright", legend = paste("Cluster", 1:3), col = 1:3, pch = 19, cex = 0.7)

# Plot 4: Resting BP vs Max Heart Rate
plot(data$trestbps, data$thalach, col = data$KMeans_Cluster, pch = 19,
     xlab = "Resting BP", ylab = "Max Heart Rate",
     main = "Resting BP vs Max Heart Rate")
legend("topright", legend = paste("Cluster", 1:3), col = 1:3, pch = 19, cex = 0.7)

# Plot 5: Cholesterol vs ST Depression
plot(data$chol, data$oldpeak, col = data$KMeans_Cluster, pch = 19,
     xlab = "Cholesterol", ylab = "ST Depression",
     main = "Cholesterol vs ST Depression")
legend("topright", legend = paste("Cluster", 1:3), col = 1:3, pch = 19, cex = 0.7)

# Plot 6: Age vs Cholesterol
plot(data$age, data$chol, col = data$KMeans_Cluster, pch = 19,
     xlab = "Age", ylab = "Cholesterol",
     main = "Age vs Cholesterol")
legend("topright", legend = paste("Cluster", 1:3), col = 1:3, pch = 19, cex = 0.7)
par(mfrow = c(1, 1))
print("\nCreated 6 within-cluster relationship scatter plots using available features\n")











