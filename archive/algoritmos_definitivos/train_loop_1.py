# %%
import time
from model1 import UNet
import torch.nn as nn
import torch
# %%

def train_loop_1(model,n_epochs, train_loader,device,optimizer,weights, gamma = 2):
    '''
    Funtion to initialize training loop of the Model UNET
    '''
    start_time = time.time()
    train_losses = []

    for epoch in range(n_epochs):  # adjust the number of epochs as needed
        for batch_x, batch_y in train_loader:
            model.to(device)
            # Move the data to the device (CPU or GPU)
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass
            # Forward pass
            outputs = model(batch_x.float())
            BCE_loss = nn.CrossEntropyLoss(weight=weights, reduction='mean')
            loss = BCE_loss(outputs, batch_y.float())
            pt = torch.exp(loss)
            F_loss = (1 - pt) ** gamma * loss


        # Backward pass
            F_loss.backward()

            # Update the model parameters
            optimizer.step()
        train_losses.append(F_loss.item())
        # Print the loss at each epoch
        print(f"Epoch {epoch}, Loss: {F_loss.item()}")
    
    
    end_time = time.time()
    total_time = (end_time - start_time)/60
    print(f"Total Training Time: {total_time} minutes")
    return model,train_losses

# %%