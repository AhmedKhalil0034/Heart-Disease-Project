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
#write.csv(data, "Heartdiseas.csv", row.names = FALSE)

#Feature Engineering & Preprocessing
numeric_cols <- c("age", "trestbps", "chol", "thalach", "oldpeak")

data_scaled <- data
data_scaled[numeric_cols] <- scale(data[numeric_cols])

library(fastDummies)
cat_cols <- c("sex", "cp", "fbs", "restecg", "exang", "slope")

data_prep <- dummy_cols(
  data_scaled,
  select_columns = cat_cols,
  remove_first_dummy = FALSE,      # keep all levels for interpretability
  remove_selected_columns = TRUE   # drop original categorical columns
)

data_analysis <- data
data_analysis$AgeGroup <- cut(
  data$age,
  breaks = c(0, 45, 60, 100),
  labels = c("Young", "Middle", "Senior"),
  right = TRUE
)
data_analysis$HighBP <- ifelse(data$trestbps > 140, 1, 0)

final_cluster_data <- data_prep

write.csv(final_cluster_data, "heart_disease_preprocessed.csv", row.names = FALSE)

head(final_cluster_data)
summary(final_cluster_data[, numeric_cols])
str(final_cluster_data)

# kmeans clustering 
install.packages("cluster")
install.packages("factoextra")
library("cluster")
library("factoextra")
# find the best k for all features 
data_scaled<-scale(data)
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
kc <- kmeans(data_scaled, centers = 2)
kc
# draw clusters 
fviz_cluster(kc, data = data_scaled)
# find optimal k with removing some features 
data1<-data[, c("restecg", "fbs", "cp", "thalach","exang")]
data_scaled1<-scale(data1)
fviz_nbclust(data_scaled1,kmeans,method="wss")
fviz_nbclust(data_scaled1,kmeans,method="silhouette")

kc1 <- kmeans(data_scaled1, centers = 2)
kc1
# draw clusters 
fviz_cluster(kc1, data = data_scaled1)

kc2 <- kmeans(data_scaled1, centers = 8)
kc2
# draw clusters 
fviz_cluster(kc2, data = data_scaled1)

data2 <- data[, c("age", "fbs", "chol", "thalach")]
data_scaled2 <-scale(data2)
fviz_nbclust(data_scaled2,kmeans,method="wss")
fviz_nbclust(data_scaled2,kmeans,method="silhouette")
#  the best k =2 for 4 features
kc <- kmeans(data_scaled2, centers = 2)
kc
# draw clusters 
fviz_cluster(kc, data = data_scaled2)

data3<- data[, c("age", "oldpeak", "chol", "slope")]
data_scaled3<- scale(data3)
fviz_nbclust(data_scaled3,kmeans,method="wss")
fviz_nbclust(data_scaled3,kmeans,method="silhouette")
#  the best k =2 
kc <- kmeans(data_scaled3, centers = 2)
kc
# draw clusters 
fviz_cluster(kc, data = data_scaled3)

data4<- data[, c( "oldpeak", "chol", "slope")]
data_scaled4 <- scale(data4) 
fviz_nbclust(data_scaled4,kmeans,method="wss")
fviz_nbclust(data_scaled4,kmeans,method="silhouette")
#  the best k =2 
kc1 <- kmeans(data_scaled4, centers = 2)
kc1
fviz_cluster(kc1, data = data_scaled4)
kc2 <- kmeans(data_scaled4, centers = 6)
kc2
fviz_cluster(kc2, data = data_scaled4)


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

