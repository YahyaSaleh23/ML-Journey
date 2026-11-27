import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import floor
from sklearn.metrics import r2_score
#load the data
df1 = pd.read_csv("Salary_Data1.csv")
df2 = pd.read_csv("Salary_Data2.csv")

print(df1.head(5))
print("kaggle salary_data\n")
print(df2.head(5))

#combine and clean the data
df2 = df2.drop(columns=['Age','Gender','Education Level','Job Title'])

df2 = df2.rename(columns={"Years of Experience": "YearsExperience"})
df = pd.concat([df1,df2], ignore_index=True)
#drop null values
df = df.dropna()
#save the data
df.to_csv("updated_Salary_Data.csv", index=False)

x = df['YearsExperience']
y = df['Salary']
plt.scatter(x,y, c='b', label='Salary and Experience')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.show()

#clear outliers using z-score
df_z_score = df[abs((df - df.mean())/df.std()) <= 2].dropna() 

def cluster_sampling(df,k):
    #get sample size
    size = len(df)
    df_test = pd.DataFrame(columns=df.columns)
    step = int(size / k)
    sample = int(floor(step * .1))
    for i in range(k):
        start = i * step 
        end = ((i+1) * step) +1 
        cluster = df.iloc[start:end] 
        c1 = cluster.head(sample)
        c2 = cluster.tail(sample)
        df_test = pd.concat([df_test,c1,c2], ignore_index=True)
    #filter df to get only x_train
    df_train = df[~df.isin(df_test)].dropna()
    x_train = df_train['YearsExperience']
    x_test = df_test['YearsExperience']
    y_train = df_train['Salary']
    y_test = df_test['Salary']

    return x_train,x_test,y_train,y_test

x_train,x_test,y_train,y_test = cluster_sampling(df_z_score,4)
#check if our algorithm sampling correctly

plt.scatter(x_train,y_train, c='b', label='Training Data')
plt.scatter(x_test,y_test,c='r', label="Testing Data")
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.show()

def compute_f_wb(w,x,b):
  m = x.shape[0]
  f_wb = np.zeros(m)
  for i in range(m):
    f_wb[i] = (w * x[i]) + b
  return f_wb

def compute_cost_gradient(w,b,x,y):
    m = x.shape[0]
    dj_dw = 0
    dj_db = 0
    for i in range(m):
            dj_dw += ((((w * x[i]) + b) - y[i]) * x[i])
            dj_db += (((w * x[i]) + b) - y[i])
    dj_dw = dj_dw / m
    dj_db = dj_db / m
    return dj_dw,dj_db

def gradient_descent(w,b,alpha,num_iters,x,y):
    w_temp = w
    b_temp = b
    for i in range(num_iters):
        dj_dw,dj_db = compute_cost_gradient(w_temp,b_temp,x,y)
        w_temp = w_temp - (alpha * dj_dw)
        b_temp = b_temp - (alpha * dj_db)
    return w_temp,b_temp

iterations = 10000
alpha = 1.0e-2
base_w = 0
base_b = 0
final_w,final_b = gradient_descent(base_w,base_b,alpha,iterations,x_train.values,y_train.values)
print(f"final w = {final_w}")
print(f"final b = {final_b}")


y_pred = compute_f_wb(final_w,x_test.values,final_b)
accuracy = r2_score(y_test,y_pred)
print(f"model accuracy: {accuracy * 100:.2f}%")