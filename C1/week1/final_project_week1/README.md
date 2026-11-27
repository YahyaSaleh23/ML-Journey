## Simple ML Model

**This project is to practice gradient descent and the fundamentals of probability and statistics.**

Here is the walkthrough of the project:

1- Cleaning the data

After getting the sample from Kaggle, I started to filter and use z-score to get rid of outliers.

2- Sampling

Used cluster sampling to apply this technique.
It needs your sample and k for the number of clusters.
The algorithm takes the first 10% and last 10% from each cluster
and combines them to make a small sample for testing.

![sampleShape](Testing_Sample.png)

3- Model

Used Linear Regression
and the gradient descent algorithm to reach the minimum values for the parameters.

4- Testing

Using R2 test.
Model got 90.9% accuracy.