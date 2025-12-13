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
data$restecg <- as.factor(data$restecg)
data$exang <- as.factor(data$exang)
data$slope <- as.factor(data$slope)
str(data)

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
numeric_cols <- c("age", "trestbps", "chol", "thalach", "oldpeak") 
clustering_data <- data[, numeric_cols]
#Scaling
data_scaled <- scale(clustering_data)
summary(data_scaled)
data_scaled_df <- as.data.frame(data_scaled)

# kmeans clustering 
install.packages("cluster")
install.packages("factoextra")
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
#  the best k = 2 for all features 
kc <- kmeans(data_scaled, centers = 2 , nstart = 25,
             iter.max = 500 )
kc
# Total sum of squares
tss <- sum(scale(data_scaled, scale = FALSE)^2)

# Between-cluster sum of squares
bss <-kc$betweenss

# Ratio BSS/TSS
ratio <- bss / tss
tss
bss 
ratio # 24.7 %

# draw clusters 
fviz_cluster(kc, data = data_scaled)
# find optimal k with removing some features 
data1 <- data[, c("thalach","restecg")]
data_scaled1 <- scale(data1)
fviz_nbclust(data_scaled1, kmeans, method = "wss")
fviz_nbclust(data_scaled1, kmeans, method = "silhouette")
kc1 <- kmeans(data_scaled1, centers = 4, nstart = 25, iter.max = 500)
fviz_cluster(kc1, data = data_scaled1)
# Total sum of squares
tss <- sum(scale(data_scaled1, scale = FALSE)^2)

# Between-cluster sum of squares
bss <-kc1$betweenss

# Ratio BSS/TSS
ratio <- bss / tss
tss
bss 
ratio # 83.18 % 
# Subset 2
data2 <- data[, c("age", "chol", "thalach")]
data_scaled2 <- scale(data2)
fviz_nbclust(data_scaled2, kmeans, method = "wss")
fviz_nbclust(data_scaled2, kmeans, method = "silhouette")
kc2 <- kmeans(data_scaled2, centers = 3,nstart = 25, iter.max = 500)
fviz_cluster(kc2, data = data_scaled2)
# Total sum of squares
tss <- sum(scale(data_scaled2, scale = FALSE)^2)

# Between-cluster sum of squares
bss <-kc2$betweenss
# Ratio BSS/TSS
ratio <- bss / tss
tss
bss 
ratio # 47.5% 
# Subset 3
data3 <- data[, c("age", "oldpeak", "chol")]
data_scaled3 <- scale(data3)
fviz_nbclust(data_scaled3, kmeans, method = "wss")
fviz_nbclust(data_scaled3, kmeans, method = "silhouette")
kc3 <- kmeans(data_scaled3, centers = 3,nstart = 25, iter.max = 500)
fviz_cluster(kc3, data = data_scaled3)
# Total sum of squares
tss <- sum(scale(data_scaled3, scale = FALSE)^2)

# Between-cluster sum of squares
bss <-kc3$betweenss

# Ratio BSS/TSS
ratio <- bss / tss
tss
bss 
ratio # 45.6%

# hierarchical clustering 
data_scale<-scale(data)
distination<- dist(data_scale)
plot(hierarchical_clustring, labels = FALSE, hang = -1)
hierarchical_clustring<-hclust(distination,method = "ward.D2")
par(mar = c(4,4,2,2))
plot(hierarchical_clustring)
clusters_hc<-cutree(hierarchical_clustring,k=3)
data$HC_Cluster<-clusters_hc
table(data$HC_Cluster)
plot(data[,1],data[,2],col=data$HC_Cluster,pch=19,xlab = "feature 1",ylab = "feature 2")
#DBSCAN 
install.packages("dbscan")
library(dbscan)
kNNdistplot(data_scale,k=5)
abline(h=3,col="red")
DB_SCAN <- dbscan(data_scale,eps=3,minPts = 5)
data$DBSCAN_cluster<-DB_SCAN$cluster
table(data$DBSCAN_cluster)plot(data[,1],data[,2],col=data$DBSCAN_cluster +1,pch=19,xlab = "feature 1",ylab = "feature 2")








# Gwargios Task
install.packages("cluster")
library(cluster)
install.packages("corrplot")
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




