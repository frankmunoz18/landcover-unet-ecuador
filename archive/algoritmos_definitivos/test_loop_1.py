# %%
import time
from model1 import UNet
import torch
import torch.nn as nn


def test_loop_1(model,num_epochs, test_loader, device,weights, gamma = 2):
    '''
    Function to initialize test loop for a model UNet
    '''
    
    val_losses = []
    early_stopping_patience = 100
    best_val_loss = float('inf')
    patience = early_stopping_patience
    F_val_loss = 0
    val_loss = 0
    start_time = time.time()
    for epoch in range(num_epochs):
        model.eval()    
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                outputs_test = model(x.float())
                BCE_loss = nn.CrossEntropyLoss(weight=weights, reduction='mean')
                loss = BCE_loss(outputs_test, y.float())
                pt = torch.exp(loss)
                F_loss = (1 - pt) ** gamma * loss
                F_val_loss += F_loss.item()
        val_loss /= len(test_loader)  # average loss over the validation set
        val_losses.append(F_val_loss)  # append to the list
        print(f"Epoch {epoch}, Val Loss: {F_val_loss}") ## {val_loss:.4f}
    ##print("Model weights:", model.state_dict()['weight'].mean())  # Print model weights
    ##print("Optimizer state:", optimizer.state_dict())  # Print optimizer state
    # Early stopping
        if val_loss > best_val_loss:
            patience -= 1
        else:
            best_val_loss = val_loss
            patience = early_stopping_patience

        if patience == 0:
            print("Early stopping at epoch", epoch+1)
            break

    end_time = time.time()
    total_time = (end_time - start_time)/60
    print(f"Total Testing Time: {total_time} minutes")
    return val_losses
# %%