# Binary-Classification-with-Neural-Networks-on-the-Census-Income-Dataset
## NAME : AKSHAY KARTHICK ASR
## REG.NO : 212224230015
## AIM
To develop a neural network classification model using PyTorch to predict whether an individual earns more than $50,000 annually based on demographic and employment features.

## THEORY
Classification problems involve predicting discrete output labels based on input features. In this case, the task is a binary classification problem where the output is either income ≤50K or >50K.
Traditional machine learning models may struggle to effectively handle mixed data types such as categorical and continuous features. Neural networks, particularly feedforward networks, can model complex relationships in such datasets.

## DESIGN STEPS
### STEP 1: Data Preparation
Load the dataset and separate it into categorical, continuous, and target label columns. 


### STEP 2: Create Tensors and Split Dataset  

Convert the processed data into PyTorch tensors. Split the dataset into training (25,000 samples) and testing (5,000 samples).

### STEP 3:  Initialize the Neural Network Model
Define a TabularModel class using embedding layers for categorical data and batch normalization for continuous data. Add a fully connected layer with 50 neurons and a dropout layer (p = 0.4).

### STEP 4: Define Loss Function and Optimizer
Use CrossEntropyLoss as the loss function and Adam optimizer with a learning rate of 0.001.

### STEP 5: Train the Model
Train the model for 300 epochs. In each epoch, perform forward propagation, compute loss, backpropagate gradients, and update weights.

### STEP 6: Evaluate the Model
Test the trained model on the test dataset. Calculate the test loss and classification accuracy.  

### STEP 7: Make Predictions
Use the trained model to predict the income class (>50K or ≤50K) for new input data.

## PROGRAM
```
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

torch.manual_seed(42)

df = pd.read_csv('income.csv')

cat_cols = df.select_dtypes(include='object').columns.tolist()
cat_cols.remove('income')

cont_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
y_col = 'income'

for col in cat_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

df[y_col] = LabelEncoder().fit_transform(df[y_col])

X_cat = df[cat_cols].values
X_cont = df[cont_cols].values
y = df[y_col].values

scaler = StandardScaler()
X_cont = scaler.fit_transform(X_cont)

Xc_train, Xc_test, Xn_train, Xn_test, y_train, y_test = train_test_split(
    X_cat, X_cont, y, train_size=25000, test_size=5000, random_state=42
)

Xc_train = torch.tensor(Xc_train, dtype=torch.long)
Xc_test = torch.tensor(Xc_test, dtype=torch.long)

Xn_train = torch.tensor(Xn_train, dtype=torch.float)
Xn_test = torch.tensor(Xn_test, dtype=torch.float)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

cat_sizes = [len(df[col].unique()) for col in cat_cols]
emb_sizes = [(size, min(50, (size+1)//2)) for size in cat_sizes]

class TabularModel(nn.Module):
    def __init__(self, emb_sizes, n_cont):
        super().__init__()
        self.embeds = nn.ModuleList([nn.Embedding(x, y) for x,y in emb_sizes])
        self.bn_cont = nn.BatchNorm1d(n_cont)
        n_emb = sum([y for x,y in emb_sizes])
        self.fc1 = nn.Linear(n_emb + n_cont, 50)
        self.dropout = nn.Dropout(0.4)
        self.out = nn.Linear(50, 2)

    def forward(self, x_cat, x_cont):
        x = [e(x_cat[:,i]) for i,e in enumerate(self.embeds)]
        x = torch.cat(x, 1)
        x_cont = self.bn_cont(x_cont)
        x = torch.cat([x, x_cont], 1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.out(x)
        return x

model = TabularModel(emb_sizes, Xn_train.shape[1])

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(300):
    model.train()
    y_pred = model(Xc_train, Xn_train)
    loss = criterion(y_pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    preds = model(Xc_test, Xn_test)
    loss = criterion(preds, y_test)
    _, predicted = torch.max(preds, 1)
    acc = (predicted == y_test).sum().item() / len(y_test)

print("Test Loss:", loss.item())
print("Test Accuracy:", acc)
```

### OUTPUT
<img width="277" height="55" alt="Screenshot 2026-05-19 at 1 03 06 PM" src="https://github.com/user-attachments/assets/f594fcfe-1069-4893-a24d-7f1d77b73e68" />

## RESULT
Thus, a neural network classification model using PyTorch to predict whether an individual earns more than $50,000 annually based on demographic and employment features is successfully created.
