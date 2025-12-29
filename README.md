# Restaurant Profit Prediction using Linear Regression

## 📌 Project Overview

This project implements **univariate linear regression from scratch** using **gradient descent** to predict whether opening a restaurant branch in a city will be profitable based on the city’s population.

The model learns the relationship between **city population** and **restaurant profit/loss**, and can be used to help decide **where to open new restaurant branches**.

---

## 📊 Dataset Description

The dataset consists of **historical data from different cities**.

### Input Feature (`x_train`)
- Represents **population of the city**
- Unit: **100,000 people (100k)**
- Example:
  - `x = 1.0` → 100,000 people
  - `x = 3.5` → 350,000 people

### Target Variable (`y_train`)
- Represents **profit or loss of a restaurant**
- Unit: **$10,000**
- Positive value → profit  
- Negative value → loss  

### Dataset Used

```text
x_train = [100, 200, 150, 250, 300, 275]
y_train = [-205.7, 56.8, -107.6, 100, 115, 131]
```

> Note: `x_train` is **feature-scaled (standardized)** before training to improve gradient descent stability.

---

## 🎯 Problem Statement

Given the population of a city, predict the **expected profit or loss** of opening a restaurant in that city.

This helps answer:
> **Should we open a restaurant branch in a city with a given population?**

---

## 🧠 Model Description

We use **simple linear regression**:

\[
f_{w,b}(x) = wx + b
\]

Where:
- `w` = weight (slope)
- `b` = bias (intercept)

---

## 📉 Cost Function

The model is trained by minimizing the **mean squared error cost function**:

\[
J(w,b) = \frac{1}{2m}\sum_{i=1}^{m}(wx^{(i)} + b - y^{(i)})^2
\]

---

## ⚙️ Optimization Method

- **Batch Gradient Descent**
- Learning rate (`α`) = **0.01**
- Iterations = **1500**

Gradients:
\[
\frac{\partial J}{\partial w} = \frac{1}{m}\sum (f_{w,b}(x^{(i)}) - y^{(i)})x^{(i)}
\]

\[
\frac{\partial J}{\partial b} = \frac{1}{m}\sum (f_{w,b}(x^{(i)}) - y^{(i)})
\]

---

## 📈 Results & Visualization

The project generates:
- A **scatter plot** of training data  
- A **best-fit regression line**
- Cost decreasing over iterations (convergence)

Saved figures:
- `datascatter.png`
- `linear_regression_results.png`

---

## 🔮 Predictions

After training, the model predicts profit for new city populations:

- **Population = 35,000**
- **Population = 70,000**

Predicted profits are printed in **actual dollars**.

Example:
```text
For population = 35,000, we predict a profit of $XXXX.XX
For population = 70,000, we predict a profit of $XXXX.XX
```

---

## 📦 Technologies Used

- Python
- NumPy
- Matplotlib
- Math & Copy libraries

---

## ✅ Key Takeaways

- Feature scaling is essential for stable gradient descent
- Cost does **not need to be zero** to indicate a good model
- Linear regression provides a simple but powerful decision-making tool
- This project demonstrates **core machine learning fundamentals**

---

## 📚 Inspiration

This project is inspired by **Andrew Ng’s Machine Learning course** and is part of a learning exercise to understand linear regression and gradient descent at a low level.
