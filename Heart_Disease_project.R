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
