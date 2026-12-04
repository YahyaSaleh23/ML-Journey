import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pyparsing import alphas
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
#load the data
df = pd.read_csv('updated_Used_Cars.csv')

# perpare the data
x = df[['age_of_car','engine_capacity(CC)','km_driven']]
y= df['price'].to_numpy()
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)

def mu_sigma(x,columns):
    mu = {}
    sigma = {}
    for col in columns:
        mu[col] = float(x[col].mean())
        sigma[col] = float(x[col].std())
    return mu,sigma


def z_score_scaling(x,columns, mu, sigma):
    for col in columns:
        x[col] = (x[col] - mu[col]) / sigma[col]
    return x


col = ['age_of_car', 'engine_capacity(CC)', 'km_driven']
mu, sigma = mu_sigma(x_train, col)
# scale the data
x_train = z_score_scaling(x_train, col, mu, sigma).reset_index(drop=True).to_numpy()
x_test = z_score_scaling(x_test, col, mu, sigma).reset_index(drop=True).to_numpy()

#modeling
def compute_f_wb(x,w,b):
    m= x.shape[0]
    f_wb = np.zeros([m])
    for i in range(m):
        f_wb[i] = np.dot(w,x[i]) + b
    return f_wb


def compute_cost(w,b,x,y,f_wb):
    m = x.shape[0]
    cost = (1/(2*m)) * np.sum(np.square(f_wb - y))
    return cost

def compute_gradient(x,y,w,b,f_wb):
    m,n = x.shape
    dj_dw = np.zeros(n)
    dj_db = 0
    cost_hist = []
    for i in range(m):
        cost = f_wb[i] - y[i]
        cost_hist.append(cost)
        for j in range(n):
            dj_dw[j] += cost * x[i][j]
        dj_db += cost   
    dj_dw /= m
    dj_db /= m
    return dj_dw, dj_db

def gradient_descent(x,y,alpha,w,b, num_iters):
    w_init = w
    b_init = b
    cost_hist = []
    for i in range(num_iters):
        f_wb = compute_f_wb(x,w_init,b_init)
        cost = compute_cost(w_init,b_init,x,y,f_wb)
        cost_hist.append(cost)
        dj_dw,dj_db = compute_gradient(x,y,w_init,b_init,f_wb)
        w_init -= (alpha * dj_dw)
        b_init -= (alpha * dj_db)
        print(i)
    return w_init,b_init,cost_hist

def plot_cost(cost_hist,counter):
    fig, ax = plt.subplots(1,counter,figsize=(15,6))
    counter = 0
    for alpha, cost in cost_hist.items():
        ax[counter].plot(cost)
        ax[counter].set_title(f"alpha = {alpha:.1e}")
        counter += 1
    
    ax[0].set_ylabel("Cost")
    ax[0].set_xlabel("Iterations")
    plt.show()

def compute_alpha(x,y,w,b):
    temp_iters = 100
    costs = {} 
    alpha = 1.0e-4
    counter = 0
    while alpha < 1:
        alpha *= 3
        final_w,final_b,cost_hist = gradient_descent(x,y,alpha,w,b,temp_iters)
        costs[alpha] = cost_hist
        counter += 1
    return costs,counter



w = np.zeros(3)
b = 0
costs,counter = compute_alpha(x_train,y_train,w,b)
plot_cost(costs,counter)
#reinitionlaze w and b
w = np.zeros(3)
b = 0
alpha = 6.6e-1
num_iters = 10
final_w,final_b,cost_hist = gradient_descent(x_train,y_train,alpha,w,b,num_iters)

y_pred = compute_f_wb(x_test,final_w,final_b)
accuracy = r2_score(y_test,y_pred)
print(f"Final w: {final_w}")
print(f"Final b: {final_b}")
print(f"accuracy: {accuracy * 100:.2f}%")