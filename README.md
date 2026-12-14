# Homemade Machine Learning

> 🇺🇦 UKRAINE [IS BEING ATTACKED](https://war.ukraine.ua/) BY THE RUSSIAN ARMY. CIVILIANS ARE BEING KILLED, AND RESIDENTIAL AREAS ARE BEING BOMBED.
>
> - Help Ukraine through:
>   - [Serhiy Prytula Charity Foundation](https://prytulafoundation.org/en/)
>   - [Come Back Alive Charity Foundation](https://savelife.in.ua/en/donate-en/)
>   - [National Bank of Ukraine](https://bank.gov.ua/en/news/all/natsionalniy-bank-vidkriv-spetsrahунок-для-збору-коштів-на-потреби-армії)
> - More information: [war.ukraine.ua](https://war.ukraine.ua/) and [MFA of Ukraine](https://twitter.com/MFA_Ukraine)

---

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/trekhleb/homemade-machine-learning/master?filepath=notebooks)

> _Read this in other languages:_ [_Español_](README.es-ES.md)

> _You might also be interested in:_
> - _[Homemade GPT • JS](https://github.com/trekhleb/homemade-gpt-js)_
> - _[Interactive Machine Learning Experiments](https://github.com/trekhleb/machine-learning-experiments)_

_For the Octave/MatLab version of this repository, please check out the [machine-learning-octave](https://github.com/trekhleb/machine-learning-octave) project._

This repository contains examples of popular machine learning algorithms implemented in **Python**, with the mathematics behind them explained. Each algorithm includes an interactive **Jupyter Notebook** demo that allows you to experiment with training data, algorithm configurations, and immediately view the results, charts, and predictions **right in your browser**. Most explanations are based on [Andrew Ng's excellent Machine Learning course](https://www.coursera.org/learn/machine-learning).

The purpose of this repository is **not** to implement machine learning algorithms using one-line functions from third-party libraries. Instead, the goal is to practice implementing these algorithms from scratch and develop a better understanding of the mathematics behind them. That is why these implementations are called "homemade" and are not intended for production use.

## Supervised Learning

In supervised learning, we use a set of training data as input and a corresponding set of labels or "correct answers" as output. We then train our model (the parameters of a machine learning algorithm) to map the inputs to the correct outputs. The ultimate goal is to find model parameters that can continue making accurate predictions for new, unseen examples.

### Regression

In regression problems, we predict real-valued outputs. Essentially, we try to fit a line, plane, or n-dimensional surface to the training examples.

_Usage examples: stock price forecasting, sales analysis, and predicting relationships between numerical variables._

#### 🤖 Linear Regression

- 📗 [Math | Linear Regression](homemade/linear_regression) - Theory and further reading.
- ⚙️ [Code | Linear Regression](homemade/linear_regression/linear_regression.py) - Implementation example.
- ▶️ [Demo | Univariate Linear Regression](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/linear_regression/univariate_linear_regression_demo.ipynb) - Predict a country's happiness score using its economic GDP.
- ▶️ [Demo | Multivariate Linear Regression](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/linear_regression/multivariate_linear_regression_demo.ipynb) - Predict a country's happiness score using its economic GDP and freedom index.
- ▶️ [Demo | Non-linear Regression](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/linear_regression/non_linear_regression_demo.ipynb) - Use polynomial and sinusoidal features with linear regression to predict non-linear relationships.

### Classification

In classification problems, we divide input examples into categories based on specific characteristics.

_Usage examples: spam filtering, language detection, document similarity, and handwritten character recognition._

#### 🤖 Logistic Regression

- 📗 [Math | Logistic Regression](homemade/logistic_regression) - Theory and further reading.
- ⚙️ [Code | Logistic Regression](homemade/logistic_regression/logistic_regression.py) - Implementation example.
- ▶️ [Demo | Logistic Regression (Linear Boundary)](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/logistic_regression/logistic_regression_with_linear_boundary_demo.ipynb) - Predict Iris flower classes using petal length and petal width.
- ▶️ [Demo | Logistic Regression (Non-Linear Boundary)](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/logistic_regression/logistic_regression_with_non_linear_boundary_demo.ipynb) - Predict microchip validity using two parameters.
- ▶️ [Demo | Multivariate Logistic Regression | MNIST](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/logistic_regression/multivariate_logistic_regression_demo.ipynb) - Recognize handwritten digits from 28×28-pixel images.
- ▶️ [Demo | Multivariate Logistic Regression | Fashion MNIST](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/logistic_regression/multivariate_logistic_regression_fashion_demo.ipynb) - Recognize clothing categories from 28×28-pixel images.

## Unsupervised Learning

Unsupervised learning is a branch of machine learning that works with data that has not been labeled, classified, or categorized. Instead of relying on predefined answers, it identifies patterns and similarities within the data and uses them to understand new examples.

### Clustering

In clustering problems, we group training examples based on characteristics that are not known in advance. The algorithm identifies these characteristics and organizes the data into clusters.

_Usage examples: market segmentation, social network analysis, computing cluster organization, astronomical data analysis, and image compression._

#### 🤖 K-means Algorithm

- 📗 [Math | K-means Algorithm](homemade/k_means) - Theory and further reading.
- ⚙️ [Code | K-means Algorithm](homemade/k_means/k_means.py) - Implementation example.
- ▶️ [Demo | K-means Algorithm](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/k_means/k_means_demo.ipynb) - Group Iris flowers into clusters using petal length and petal width.

### Anomaly Detection

Anomaly detection, also known as outlier detection, is the process of identifying rare items, events, or observations that differ significantly from the majority of the data.

_Usage examples: intrusion detection, fraud detection, system health monitoring, and identifying unusual data points._

#### 🤖 Anomaly Detection Using Gaussian Distribution

- 📗 [Math | Anomaly Detection Using Gaussian Distribution](homemade/anomaly_detection) - Theory and further reading.
- ⚙️ [Code | Anomaly Detection Using Gaussian Distribution](homemade/anomaly_detection/gaussian_anomaly_detection.py) - Implementation example.
- ▶️ [Demo | Anomaly Detection](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/anomaly_detection/anomaly_detection_gaussian_demo.ipynb) - Detect anomalies in server performance parameters such as latency and threshold.

## Neural Networks (NN)

A neural network is not a single algorithm but rather a framework that combines multiple machine learning algorithms to process complex data inputs.

_Usage examples: image recognition, voice recognition, image processing, style transfer, language translation, and other complex prediction tasks._

#### 🤖 Multilayer Perceptron (MLP)

- 📗 [Math | Multilayer Perceptron](homemade/neural_network) - Theory and further reading.
- ⚙️ [Code | Multilayer Perceptron](homemade/neural_network/multilayer_perceptron.py) - Implementation example.
- ▶️ [Demo | Multilayer Perceptron | MNIST](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/neural_network/multilayer_perceptron_demo.ipynb) - Recognize handwritten digits from 28×28-pixel images.
- ▶️ [Demo | Multilayer Perceptron | Fashion MNIST](https://nbviewer.jupyter.org/github/trekhleb/homemade-machine-learning/blob/master/notebooks/neural_network/multilayer_perceptron_fashion_demo.ipynb) - Recognize clothing categories from 28×28-pixel images.

## Machine Learning Map

![Machine Learning Map](images/machine-learning-map.png)

The source of this machine learning topics map is [this excellent blog post](https://vas3k.ru/blog/machine_learning/).

## Prerequisites

#### Installing Python

Make sure you have [Python installed](https://realpython.com/installing-python/) on your machine.

You may want to use Python's standard [venv](https://docs.python.org/3/library/venv.html) library to create virtual environments. This allows Python, `pip`, and all project dependencies to be installed and managed locally, helping you avoid conflicts with system-wide packages and their versions.

#### Installing Dependencies

Install all the dependencies required for this project by running:

```bash
pip install -r requirements.txt
```

#### Launching Jupyter Locally

All demos can be viewed directly in your browser without installing Jupyter locally. However, if you want to run [Jupyter Notebook](http://jupyter.org/) on your machine, execute the following command from the project's root directory:

```bash
jupyter notebook
```

Jupyter Notebook will then be available at `http://localhost:8888`.

#### Launching Jupyter Remotely

Each algorithm section includes demo links to [Jupyter NBViewer](http://nbviewer.jupyter.org/), an online notebook viewer that lets you view code, charts, and datasets directly in your browser without installing anything locally.

If you want to modify the code and experiment with a demo notebook, you can launch it using [Binder](https://mybinder.org/). Simply click the **"Execute on Binder"** link in the top-right corner of the NBViewer page.

![](./images/binder-button-place.png)

## Datasets

The datasets used in the Jupyter Notebook demos can be found in the [data folder](data).

## Supporting the Project

You can support this project through ❤️ [GitHub Sponsors](https://github.com/sponsors/trekhleb) or ❤️ [Patreon](https://www.patreon.com/trekhleb).

## Author

- [@trekhleb](https://trekhleb.dev)
