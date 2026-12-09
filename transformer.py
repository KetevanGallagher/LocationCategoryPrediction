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
from sklearn.metrics import confusion_matrix, recall_score, accuracy_score
import matplotlib.pyplot as plt

numCat = 31

def load_split(path, k):
    rows = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)

    target = torch.tensor(rows[:, 1], dtype=torch.long)

    # Categories are in even columns
    neighbors = torch.tensor(rows[:, 3:2 + 2*k:2], dtype=torch.long)

    # Distances are in odd columns
    distances = torch.tensor(rows[:, 2:2 + 2*k:2], dtype=torch.float32)

    print("Neighbors:", neighbors.shape)
    print("Distances:", distances.shape)

    return TensorDataset(neighbors, distances, target)



def train_net(net, train_loader, val_loader, learning_rate=0.01, num_epochs=30):
    hidden_size = net.hidden_size
    ch = net.pooling

    ########################################################################
    # Fixed PyTorch random seed for reproducible result
    torch.manual_seed(1000)
    ########################################################################

    # Define the Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=0.0001)

    ########################################################################
    # Set up some numpy arrays to store the training/validation loss/accuracy
    train_acc = np.zeros(num_epochs)
    train_loss = np.zeros(num_epochs)
    val_acc = np.zeros(num_epochs)
    val_loss = np.zeros(num_epochs)

    #track the best acc
    best_val_acc = 0.0
    best_model_path = get_model_name(
        net.name, hidden_size, ch, learning_rate, "best"
    )

    ########################################################################
    # Train the network
    start_time = time.time()

    for epoch in range(num_epochs):
        net.train()
        total_train_loss = 0.0
        total_train_acc = 0.0
        total_epoch = 0

        for i, data in enumerate(train_loader, 0):
            # Get the inputs
            neighbors, distances, labels = data

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass, backward pass, and optimize
            outputs = net(neighbors, distances)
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

        val_acc[epoch], val_loss[epoch] = evaluate(
            net, val_loader, criterion
        )

        # Save the model if validation accuracy improves
        if val_acc[epoch] > best_val_acc:
            best_val_acc = val_acc[epoch]
            torch.save(net.state_dict(), best_model_path)

        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(("Epoch {}: Train acc: {}, Train loss: {} |" +
                "Validation acc: {}, Validation loss: {}").format(
                    epoch + 1,
                    train_acc[epoch],
                    train_loss[epoch],
                    val_acc[epoch],
                    val_loss[epoch]))

    print('Finished Training')
    print("Best validation accuracy: {:.4f}".format(best_val_acc))
    print("Best model saved to:", best_model_path)

    end_time = time.time()
    elapsed_time = end_time - start_time
    print("Total time elapsed: {:.2f} seconds".format(elapsed_time))

    # Write the train/validation loss/acc into CSV file for plotting later
    np.savetxt("{}_train_acc.csv".format(best_model_path), train_acc)
    np.savetxt("{}_train_loss.csv".format(best_model_path), train_loss)
    np.savetxt("{}_val_acc.csv".format(best_model_path), val_acc)
    np.savetxt("{}_val_loss.csv".format(best_model_path), val_loss)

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
    # plt.show()
    plt.savefig("{}_transformer_acc.png".format(path))
    plt.close()
    plt.figure()
    plt.title("Train vs Validation Loss")
    plt.plot(range(1,n+1), train_loss, label="Train")
    plt.plot(range(1,n+1), val_loss, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc='best')
    plt.close()
    # plt.show()
    


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_epoch = 0

    with torch.no_grad():
        for i, data in enumerate(loader, 0):
            neighbors, distances, labels = data

            outputs = model(neighbors, distances)
            loss = criterion(outputs, labels)
            correct = outputs.argmax(dim=1) == labels
            total_acc += int(correct.sum())
            total_loss += loss.item()
            total_epoch += len(labels)

    acc = float(total_acc) / total_epoch
    loss = float(total_loss) / (i + 1)

    return acc, loss

def get_model_name(name, hidden_size, pooling, learning_rate, epoch):
    """ Generate a name for the model consisting of all the hyperparameter values

    Args:
        config: Configuration object containing the hyperparameters
    Returns:
        path: A string with the hyperparameter name and value concatenated
    """
    path = "model_{0}_hs{1}_pl{2}_lr{3}_epoch{4}".format(name,
                                                   hidden_size, pooling,
                                                   learning_rate,
                                                   epoch)
    return path




class TransformerEncoder(nn.Module):
    def __init__(self, hidden_size):
        super(TransformerEncoder, self).__init__()
        self.attention = nn.MultiheadAttention(hidden_size, num_heads=4, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size)
        )

        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

        #for the attention
        self.distance_weight = nn.Parameter(torch.ones(4) * 0.1)

    def forward(self, x, distances):
        batch_size = x.size(0)
        seq_length = x.size(1)

        #compresses the distances
        log_distances = torch.log1p(distances)

        #closer pois get a higher bias
        distance_bias = (-self.distance_weight.view(1, 4, 1, 1)* log_distances[:, None, None, :])
        distance_bias = distance_bias.expand(batch_size, 4, seq_length, seq_length)
        distance_bias = distance_bias.reshape(batch_size * 4, seq_length, seq_length)

        #residual connections
        attention_output, _ = self.attention(x, x, x, attn_mask=distance_bias)
        x = self.norm1(x + attention_output)
        x = self.norm2(x + self.fc(x))

        return x


class TransformerClassifier(nn.Module):
    def __init__(self, k, pooling="s", hidden_size=64):
        super(TransformerClassifier, self).__init__()

        self.name = "transformer" + str(k)
        self.k = k
        self.pooling = pooling
        self.hidden_size = hidden_size

        self.categoryEmbedding = nn.Embedding(numCat, 32)
        self.distanceEmbedding = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )
        #try target token instead of sum, initialized to zero
        self.targetToken = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)

        self.layer1 = nn.Linear(64, hidden_size)
        self.layer2 = TransformerEncoder(hidden_size)
        self.layer3 = TransformerEncoder(hidden_size)
        self.fc = nn.Linear(hidden_size, numCat)
        self.drop = nn.Dropout(0.1)


    def forward(self, neighbors, distances):

        categoryVectors = self.categoryEmbedding(neighbors)
        distanceVectors = self.distanceEmbedding(torch.log1p(distances).unsqueeze(-1))

        #concatenate embeddings, we can do this bc it's a transformer
        x = torch.cat((categoryVectors, distanceVectors), dim=2)

        x = self.layer1(x)

        #if we're using target, set it up
        if self.pooling == "t":
            target = self.targetToken.expand(x.size(0), -1, -1)

            x = torch.cat((target, x), dim=1)
            targetDistances = torch.zeros(distances.size(0), 1)
            distances = torch.cat((targetDistances, distances), dim=1)

        x = self.layer2(x, distances)
        x = self.layer3(x, distances)

        # get the pooling
        if self.pooling == "t":
            x = x[:, 0, :]

        elif self.pooling == "s":
            x = torch.sum(x, dim=1)

        x = self.drop(x)
        output = self.fc(x)

        return output

startTime = time.time()


'''
for ch in ["s", "t"]:
    hs = 64
    k = 5
    train_data = load_split("train5neighborsDist.csv", k)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    valid_data = load_split("validation5neighborsDist.csv", k)
    valid_loader = DataLoader(valid_data, batch_size=64, shuffle=False)
    model5 = TransformerClassifier(k, ch)

    train_net(model5, train_loader, valid_loader, learning_rate=0.001, num_epochs=75)
    model_path = get_model_name(model5.name, hs, ch, 1e-3, "best")
    plot_training_curve(model_path, k)
    endTime = time.time()
    print("time:" +  str(endTime-startTime))

    k = 10
    train_data = load_split("train10neighborsDist.csv", k)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    valid_data = load_split("validation10neighborsDist.csv", k)
    valid_loader = DataLoader(valid_data, batch_size=64, shuffle=False)
    model10 = TransformerClassifier(k, ch)

    train_net(model10, train_loader, valid_loader, learning_rate=0.001, num_epochs=75)
    model_path = get_model_name(model10.name, hs, ch, 1e-3, "best")
    plot_training_curve(model_path, k)
    endTime = time.time()
    print("time:" +  str(endTime-startTime))

    k = 30
    train_data = load_split("train30neighborsDist.csv", k)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    valid_data = load_split("validation30neighborsDist.csv", k)
    valid_loader = DataLoader(valid_data, batch_size=64, shuffle=False)
    model30 = TransformerClassifier(k, ch)

    train_net(model30, train_loader, valid_loader, learning_rate=0.001, num_epochs=75)
    model_path = get_model_name(model30.name, hs, ch, 1e-3, "best")
    plot_training_curve(model_path, k)
    endTime = time.time()
    print("time:" +  str(endTime-startTime))

    k = 25
    train_data = load_split("train25neighborsDist.csv", k)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    valid_data = load_split("validation25neighborsDist.csv", k)
    valid_loader = DataLoader(valid_data, batch_size=64, shuffle=False)
    model25 = TransformerClassifier(k, ch)

    train_net(model25, train_loader, valid_loader, learning_rate=0.001, num_epochs=75)
    model_path = get_model_name(model25.name, hs, ch, 1e-3, "best")
    plot_training_curve(model_path, k)
    endTime = time.time()
    print("time:" +  str(endTime-startTime))

    
    model25 = TransformerClassifier(k, ch, 128)

    train_net(model25, train_loader, valid_loader, learning_rate=0.001, num_epochs=75)
    model_path = get_model_name(model25.name, 128, ch, 1e-3, "best")
    plot_training_curve(model_path, k)
    endTime = time.time()
    print("time:" +  str(endTime-startTime))
'''


# for hs in [64, 256, 128]:
#     for lr in [0.001, 0.005, 0.0001]:


#         k = 10
#         train_data = load_split("train10neighborsDist.csv", k)
#         train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
#         valid_data = load_split("validation10neighborsDist.csv", k)
#         valid_loader = DataLoader(valid_data, batch_size=64, shuffle=False)
#         model10 = TransformerClassifier(k, "t", hidden_size=hs)

#         train_net(model10, train_loader, valid_loader, learning_rate=lr, num_epochs=150)
#         model_path = get_model_name(model10.name, hs, "t", lr, "best")
#         plot_training_curve(model_path, k)
#         endTime = time.time()
#         print("time:" +  str(endTime-startTime))

k = 10

test_data = load_split("test10neighborsDist.csv", k)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

model = TransformerClassifier(k=10, pooling="t", hidden_size=64)

model_path = "model_transformer10_hs64_plt_lr0.0001_epochbest"

model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

criterion = nn.CrossEntropyLoss()

test_acc, test_loss = evaluate(model, test_loader, criterion)

print("Test accuracy:", test_acc)
print("Test loss:", test_loss)

allPreds = []
allLabels = []

with torch.no_grad():
    for neighbors, distances, labels in test_loader:
        predictions = model(neighbors, distances).argmax(dim=1)
        allPreds.extend(predictions.cpu().numpy())
        allLabels.extend(labels.cpu().numpy())

#get example poi
with open("categoryMapping.csv", "r") as f:
    id_to_category = {int(i): c for i, c in (line.strip().split(",", 1) for line in f)}

categoryNames = [id_to_category[i] for i in range(numCat)]
classIds = list(range(numCat))

#get the confusion matrix and the recall
cm = confusion_matrix(allLabels, allPreds, labels=classIds)
recalls = recall_score(allLabels, allPreds, labels=classIds, average=None, zero_division=0)
supports = np.bincount(allLabels, minlength=numCat)

print("\nRecall by category:")
print("{:<22} {:>10} {:>10}".format("Category", "Recall", "Support"))

top10 = sorted([i for i in range(numCat) if supports[i] > 0], key=lambda i: recalls[i], reverse=True)[:10]

print("\nTop 10:")
print(", ".join("{} ({:.1f}%)".format(categoryNames[i], recalls[i] * 100) for i in top10))

for i in range(numCat):
    recall = "{:.4f}".format(recalls[i]) if supports[i] > 0 else "N/A"
    print("{:<22} {:>10} {:>10}".format(categoryNames[i], recall, supports[i]))

failed = [categoryNames[i] for i in range(numCat) if recalls[i] == 0 and supports[i] > 0]
print("\nCategories with zero recall:", failed)

#print("Confusion matrix:" +  str(cm))

# Plot confusion matrix
plt.figure(figsize=(16, 14))
plt.imshow(cm, interpolation="nearest")
plt.colorbar()
plt.xticks(classIds, categoryNames, rotation=90, fontsize=8)
plt.yticks(classIds, categoryNames, fontsize=8)
plt.xlabel("Predicted category")
plt.ylabel("Actual category")
plt.title("Confusion Matrix")
plt.subplots_adjust(bottom=0.32, left=0.22, right=0.95, top=0.94)
plt.show()
plt.close()

with open("test.csv", "r") as f:
    poi_info = {r[0]: r for r in (line.strip().split(",") for line in f)}

#sample POI
sample_index = 0

with open("test10neighborsDist.csv", "r") as f:
    sample = [line.strip().split(",") for line in f][sample_index]

poi_id = sample[0]
target = int(sample[1])

print("POI ID:", poi_id)
print("Actual category:", id_to_category[target])


for i in range(k):
    distance = float(sample[2 + 2*i])
    category = id_to_category[int(sample[3 + 2*i])]
    print(category  + ", ("+ str(distance) + ")")
