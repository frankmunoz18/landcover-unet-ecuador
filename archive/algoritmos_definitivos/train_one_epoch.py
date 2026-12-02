# %%
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn


# PyTorch TensorBoard support
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
# %%
def binary_train_one_epoch(train_loader,device,optimizer,model,criterion,epoch_index,tb_writer):
    running_loss = 0.
    last_loss = 0.
    for i, data in enumerate(train_loader):
        # Every data instance is an input + label pair
        batch_x, batch_y = data     
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)    
    # Zero your gradients for every batch!
        optimizer.zero_grad()
        
    # Make predictions for this batch
        outputs = model(batch_x.float())
    # Calculate probabiities from the outputs
        m = nn.Sigmoid()
        sigmo = m(outputs)
        
    # Compute the loss and its gradients
        loss = criterion(sigmo, batch_y.float())
        loss.backward()
        
    # Adjust learning weights
        optimizer.step()
        
    # Gather data and report
    
        running_loss += loss.item()
        if i+1 == len(train_loader):
            last_loss = running_loss / len(train_loader) # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            tb_x = epoch_index * len(train_loader) + i + 1
            tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0. # check if this is the last batch of the epoch

    return last_loss
# %%
def train_one_epoch(train_loader,device,optimizer,model,criterion,epoch_index,tb_writer):
    running_loss = 0.
    last_loss = 0.
    for i, data in enumerate(train_loader):
        # Every data instance is an input + label pair
        batch_x, batch_y = data     
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)    
    # Zero your gradients for every batch!
        optimizer.zero_grad()
        
    # Make predictions for this batch
        outputs = model(batch_x.float())
        
    # Compute the loss and its gradients
        loss = criterion(outputs, batch_y.float())
        loss.backward()
        
    # Adjust learning weights
        optimizer.step()
        
    # Gather data and report
    
        running_loss += loss.item()
        if i+1 == len(train_loader):
            last_loss = running_loss / len(train_loader) # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            tb_x = epoch_index * len(train_loader) + i + 1
            tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0. # check if this is the last batch of the epoch

    return last_loss
'''
        if i % 100 == 99:
            last_loss = running_loss / 100 # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            tb_x = epoch_index * len(train_loader) + i + 1
            tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0.
'''       
    
# %%