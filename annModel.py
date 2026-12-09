import numpy as np
import random
import torch
import torch.utils.data
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
import time
import torch.optim as optim

numCat = 31

def load_split(path, k):
    rows = np.loadtxt(path, delimiter=",", dtype=np.int64, ndmin=2)
    target = torch.from_numpy(rows[:, 1])
    neighbors = torch.from_numpy(rows[:, 2:2 + k])
    onehot = F.one_hot(neighbors, num_classes=numCat).float()
    x = onehot.reshape(len(rows), k * numCat)
    return TensorDataset(x, target)


def train_net(net, train_loader, val_loader, learning_rate=0.01, num_epochs=30):
    batch_size = train_loader.batch_size
    ########################################################################
    # Fixed PyTorch random seed for reproducible result
    torch.manual_seed(1000)
    ########################################################################
    # Define the Loss function and optimizer
    # Multi-class classification: CrossEntropyLoss takes unnormalized logits
    # [batch, C] and integer class labels [batch] (softmax is applied inside).
    # Optimizer will be SGD with Momentum.
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9)
    ########################################################################
    # Set up some numpy arrays to store the training/validation loss/accuracy
    train_acc = np.zeros(num_epochs)
    train_loss = np.zeros(num_epochs)
    val_acc = np.zeros(num_epochs)
    val_loss = np.zeros(num_epochs)
    ########################################################################
    # Train the network
    start_time = time.time()
    for epoch in range(num_epochs):  # loop over the dataset multiple times
        net.train()   # evaluate() switches to eval mode, so switch back each epoch
        total_train_loss = 0.0
        total_train_acc = 0.0
        total_epoch = 0
        for i, data in enumerate(train_loader, 0):
            # Get the inputs
            inputs, labels = data
            # Zero the parameter gradients
            optimizer.zero_grad()
            # Forward pass, backward pass, and optimize
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            # Calculate the statistics
            correct = outputs.argmax(dim=1) == labels
            total_train_acc += int(correct.sum())
            total_train_loss += loss.item()
            total_epoch += len(labels)
        train_acc[epoch] = float(total_train_acc) / total_epoch
        train_loss[epoch] = float(total_train_loss) / (i + 1)
        val_acc[epoch], val_loss[epoch] = evaluate(net, val_loader, criterion)
        print(("Epoch {}: Train acc: {}, Train loss: {} |" +
               "Validation acc: {}, Validation loss: {}").format(
                   epoch + 1,
                   train_acc[epoch],
                   train_loss[epoch],
                   val_acc[epoch],
                   val_loss[epoch]))
        # Save the current model (checkpoint) to a file
        model_path = get_model_name(net.name, batch_size, learning_rate, epoch)
        torch.save(net.state_dict(), model_path)
    print('Finished Training')
    end_time = time.time()
    elapsed_time = end_time - start_time
    print("Total time elapsed: {:.2f} seconds".format(elapsed_time))
    # Write the train/validation loss/acc into CSV file for plotting later
    np.savetxt("{}_train_acc.csv".format(model_path), train_acc)
    np.savetxt("{}_train_loss.csv".format(model_path), train_loss)
    np.savetxt("{}_val_acc.csv".format(model_path), val_acc)
    np.savetxt("{}_val_loss.csv".format(model_path), val_loss)
    return val_acc


def plot_training_curve(path, k):
    import matplotlib.pyplot as plt
    train_acc = np.loadtxt("{}_train_acc.csv".format(path))
    val_acc = np.loadtxt("{}_val_acc.csv".format(path))
    train_loss = np.loadtxt("{}_train_loss.csv".format(path))
    val_loss = np.loadtxt("{}_val_loss.csv".format(path))
    plt.title("Train vs Validation Accuracy")
    n = len(train_acc) # number of epochs
    plt.plot(range(1,n+1), train_acc, label="Train")
    plt.plot(range(1,n+1), val_acc, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc='best')
    plt.show()
    plt.savefig(f"dropout{k}.png")
    plt.title("Train vs Validation Loss")
    plt.plot(range(1,n+1), train_loss, label="Train")
    plt.plot(range(1,n+1), val_loss, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc='best')
    plt.show()
    



def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_epoch = 0
    with torch.no_grad():
        for i, data in enumerate(loader, 0):
            inputs, labels = data
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            correct = outputs.argmax(dim=1) == labels
            total_acc += int(correct.sum())
            total_loss += loss.item()
            total_epoch += len(labels)
    acc = float(total_acc) / total_epoch
    loss = float(total_loss) / (i + 1)
    return acc, loss

def get_model_name(name, batch_size, learning_rate, epoch):
    """ Generate a name for the model consisting of all the hyperparameter values

    Args:
        config: Configuration object containing the hyperparameters
    Returns:
        path: A string with the hyperparameter name and value concatenated
    """
    path = "model_{0}_bs{1}_lr{2}_epoch{3}".format(name,
                                                   batch_size,
                                                   learning_rate,
                                                   epoch)
    return path



class Classifier5(nn.Module):
    def __init__(self):
        super(Classifier5, self).__init__()
        self.name = "classifier5"
        self.layer1 = nn.Linear(5 * 31, 64)
        self.bn = nn.BatchNorm1d(64)
        self.layer2 = nn.Linear(64, 42)
        self.ln = nn.LayerNorm(42)
        self.layer3 = nn.Linear(42, 31)
        self.drop = nn.Dropout(0.3)

    def forward(self, img):
        flattened = img.view(-1, 5 * 31)
        activation1 = self.drop(self.bn(F.relu(self.layer1(flattened))))
        activation2 = self.drop(self.ln(F.relu(self.layer2(activation1))))
        output = self.layer3(activation2)
        return output
model5 = Classifier5()


class Classifier10(nn.Module):
    def __init__(self):
        super(Classifier10, self).__init__()
        self.name = "classifier10"
        self.layer1 = nn.Linear(10 * 31, 128)
        self.bn = nn.BatchNorm1d(128)
        self.layer2 = nn.Linear(128, 64)
        self.ln = nn.LayerNorm(64)
        self.layer3 = nn.Linear(64, 31)

    def forward(self, img):
        flattened = img.view(-1, 10 * 31)
        activation1 = self.bn(F.relu(self.layer1(flattened)))
        activation2 = self.ln(F.relu(self.layer2(activation1)))
        output = self.layer3(activation2)
        return output
model10 = Classifier10()


class Classifier25(nn.Module):
    def __init__(self):
        super(Classifier25, self).__init__()
        self.name = "classifier25"
        self.layer1 = nn.Linear(25 * 31, 128)
        self.bn = nn.BatchNorm1d(128)
        self.layer2 = nn.Linear(128, 64)
        self.ln = nn.LayerNorm(64)
        self.layer3 = nn.Linear(64, 31)

    def forward(self, img):
        flattened = img.view(-1, 25 * 31)
        activation1 = self.bn(F.relu(self.layer1(flattened)))
        activation2 = self.ln(F.relu(self.layer2(activation1)))
        output = self.layer3(activation2)
        return output
model25 = Classifier25()



class Classifier30(nn.Module):
    def __init__(self):
        super(Classifier30, self).__init__()
        self.name = "classifier30"
        self.layer1 = nn.Linear(30 * 31, 256)
        self.bn = nn.BatchNorm1d(256)
        self.layer2 = nn.Linear(256, 128)
        self.ln = nn.LayerNorm(128)
        self.layer3 = nn.Linear(128, 31)

    def forward(self, img):
        flattened = img.view(-1, 30 * 31)
        activation1 = self.bn(F.relu(self.layer1(flattened)))
        activation2 = self.ln(F.relu(self.layer2(activation1)))
        output = self.layer3(activation2)
        return output
model30 = Classifier30()



test_data = load_split("test25neighbors.csv", 25)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

model = Classifier25()

model_path = "annModels\\model_classifier25_bs64_lr0.001_epoch29"

model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

criterion = nn.CrossEntropyLoss()

test_acc, test_loss = evaluate(model, test_loader, criterion)

print("Test accuracy:", test_acc)
print("Test loss:", test_loss)


'''

train_data5 = load_split("train5neighbors.csv", 5)
train5_loader = DataLoader(train_data5, batch_size=64, shuffle=True)
valid_data5 = load_split("validation5neighbors.csv", 5)
valid5_loader = DataLoader(valid_data5, batch_size=64, shuffle=True)
train_net(model5, train5_loader, valid5_loader, num_epochs=30, learning_rate=1e-3)
model_path = get_model_name(model5.name, 64, 1e-3, 29)
plot_training_curve(model_path, 5)

train_data10 = load_split("train10neighbors.csv", 10)
train10_loader = DataLoader(train_data10, batch_size=64, shuffle=True)
valid_data10 = load_split("validation10neighbors.csv", 10)
valid10_loader = DataLoader(valid_data10, batch_size=64, shuffle=True)
train_net(model10, train10_loader, valid10_loader, num_epochs=30, learning_rate=1e-3)
model_path = get_model_name(model10.name, 64, 1e-3, 29)
plot_training_curve(model_path, 10)

train_data25 = load_split("train25neighbors.csv", 25)
train25_loader = DataLoader(train_data25, batch_size=64, shuffle=True)
valid_data25 = load_split("validation25neighbors.csv", 25)
valid25_loader = DataLoader(valid_data25, batch_size=64, shuffle=True)
train_net(model25, train25_loader, valid25_loader, num_epochs=30, learning_rate=1e-3)
model_path = get_model_name(model25.name, 64, 1e-3, 29)
plot_training_curve(model_path, 25)

train_data30 = load_split("train30neighbors.csv", 30)
train30_loader = DataLoader(train_data30, batch_size=64, shuffle=True)
valid_data30 = load_split("validation30neighbors.csv", 30)
valid30_loader = DataLoader(valid_data30, batch_size=64, shuffle=True)
train_net(model30, train30_loader, valid30_loader, num_epochs=30, learning_rate=1e-3)
model_path = get_model_name(model30.name, 64, 1e-3, 29)
plot_training_curve(model_path, 30)
'''