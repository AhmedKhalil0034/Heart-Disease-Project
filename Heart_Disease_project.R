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
#convert categorical variables to factors
data$sex <- as.factor(data$sex)
data$cp <- as.factor(data$cp)
data$fbs <- as.factor(data$fbs)
data$exang <- as.factor(data$exang)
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
fviz_cluster(kc, data = data_scaled)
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




