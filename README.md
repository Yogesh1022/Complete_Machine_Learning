# 🧠 The Machine Learning Algorithm Hierarchy

## 1. 🎯 Supervised Learning
*(Input X → Output Y)*

| Algorithm | Complexity | Type | Description |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | Low | Regression | Fits a straight line to data. |
| **Logistic Regression**| Low | Classification | Predicts binary probabilities (Yes/No). |
| **Naive Bayes** | Low | Classification | Probabilistic; great for text/spam filtering. |
| **KNN** | Low | Classification | Classifies based on nearest neighbors. |
| **Decision Trees** | Medium | Both | Flowchart-based rules; easy to interpret. |
| **SVM** | Medium | Classification | Finds the best boundary (hyperplane) between classes. |
| **Random Forest** | Medium | Ensemble | Uses many trees to improve accuracy. |
| **XGBoost / GBM** | High | Ensemble | Sequential tree building; SOTA for tabular data. |
| **CNN** | Very High | Deep Learning | Convolutional NNs; best for images. |
| **Transformer** | Very High | Deep Learning | Attention mechanisms; best for NLP (e.g., GPT). |

## 2. 🔍 Unsupervised Learning
*(Input X Only - Finding Patterns)*

| Algorithm | Complexity | Type | Description |
| :--- | :--- | :--- | :--- |
| **K-Means** | Low | Clustering | Partitions data into K groups. |
| **PCA** | Low | Dim. Reduction | Reduces variables while keeping variance. |
| **Hierarchical** | Medium | Clustering | Builds a tree structure of clusters. |
| **DBSCAN** | Medium | Clustering | Density-based; finds outliers well. |
| **t-SNE / UMAP** | High | Visualization | Maps complex data to 2D/3D points. |
| **Autoencoders** | High | Neural Net | Compresses and reconstructs data. |
| **GANs** | Very High | Generative | Generator vs. Discriminator competition. |

## 3. 🤖 Reinforcement Learning
*(Agent → Environment → Reward)*

| Algorithm | Complexity | Method | Description |
| :--- | :--- | :--- | :--- |
| **Q-Learning** | Low | Tabular | Learns values for state-action pairs in a table. |
| **DQN** | Medium | Value-Based | Uses Neural Networks to estimate Q-values. |
| **REINFORCE** | Medium | Policy-Based | Directly optimizes the policy function. |
| **A2C / A3C** | High | Actor-Critic | One network acts, the other critiques. |
| **PPO** | High | Actor-Critic | Stable, efficient; current industry standard. |
| **AlphaZero** | Very High | Model-Based | Learns world model + Monte Carlo Tree Search. |