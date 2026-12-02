
# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from focalloss import FocalLoss
# %%
def fl_train_one_epoch(train_loader,device,optimizer,model,epoch_index,tb_writer,weights,gamma = 2):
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
        focal_loss = FocalLoss(gamma,alpha=weights)
        loss = focal_loss(outputs,batch_y.float())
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