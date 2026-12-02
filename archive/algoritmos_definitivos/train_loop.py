# %%
import time
from model1 import UNet

def train_loop(model,n_epochs, train_loader,device,optimizer,criterion):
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
            outputs = model(batch_x.float())
            loss = criterion(outputs, batch_y.float())


        # Backward pass
            loss.backward()

            # Update the model parameters
            optimizer.step()
        train_losses.append(loss.item())
        # Print the loss at each epoch
        print(f"Epoch {epoch}, Loss: {loss.item()}")
    
    
    end_time = time.time()
    total_time = (end_time - start_time)/60
    print(f"Total Training Time: {total_time} minutes")
    return model,train_losses
# %%


