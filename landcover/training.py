"""Training loops (originally ``train_one_epoch.py``, ``fl_train_one_epoch.py`` and the loop cells of ``main.py``).

Each ``*_train_one_epoch`` function makes one pass over the training data and
returns the mean loss per batch. :func:`fit` repeats it for several epochs,
validates after every epoch, logs both losses to TensorBoard and saves the
model each time the validation loss improves.

Three loss set-ups were tried:

- ``"ce"``:    weighted categorical cross-entropy on the raw outputs (multiclass)
- ``"focal"``: focal loss with balanced/frequency class weights as alpha
- ``"bce"``:   binary cross-entropy on sigmoid outputs (presence/absence of one cover)
"""

import os
from datetime import datetime

import torch
from torch.utils.tensorboard import SummaryWriter

from .losses import FocalLoss


def train_one_epoch(train_loader, device, optimizer, model, criterion, epoch_index, tb_writer):
    """One epoch with a loss computed on the raw model outputs (e.g. ``nn.CrossEntropyLoss``)."""
    running_loss = 0.
    last_loss = 0.
    for i, data in enumerate(train_loader):
        # Every data instance is an input + label pair
        batch_x, batch_y = data
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()                       # zero the gradients for every batch
        outputs = model(batch_x.float())            # predictions for this batch
        loss = criterion(outputs, batch_y.float())  # loss and its gradients
        loss.backward()
        optimizer.step()                            # adjust the weights

        running_loss += loss.item()
        if i + 1 == len(train_loader):  # last batch of the epoch: report the mean loss per batch
            last_loss = running_loss / len(train_loader)
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            tb_x = epoch_index * len(train_loader) + i + 1
            tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0.

    return last_loss


def binary_train_one_epoch(train_loader, device, optimizer, model, criterion, epoch_index, tb_writer):
    """One epoch for binary experiments: sigmoid on the outputs, then ``criterion`` (``nn.BCELoss``)."""
    running_loss = 0.
    last_loss = 0.
    for i, data in enumerate(train_loader):
        batch_x, batch_y = data
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_x.float())
        probabilities = torch.sigmoid(outputs)            # scores -> probabilities in 0-1
        loss = criterion(probabilities, batch_y.float())
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if i + 1 == len(train_loader):
            last_loss = running_loss / len(train_loader)
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            tb_x = epoch_index * len(train_loader) + i + 1
            tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0.

    return last_loss


def fl_train_one_epoch(train_loader, device, optimizer, model, epoch_index, tb_writer, weights, gamma=2):
    """One epoch with :class:`FocalLoss` (``weights`` = per-class alpha, ``gamma`` = focusing factor)."""
    running_loss = 0.
    last_loss = 0.
    focal_loss = FocalLoss(gamma, alpha=weights)
    for i, data in enumerate(train_loader):
        batch_x, batch_y = data
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_x.float())
        loss = focal_loss(outputs, batch_y.float())
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if i + 1 == len(train_loader):
            last_loss = running_loss / len(train_loader)
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            tb_x = epoch_index * len(train_loader) + i + 1
            tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0.

    return last_loss


def fit(model, train_loader, test_loader, optimizer, device, loss_type, epochs, log_dir,
        model_path_template, criterion=None, weights=None, gamma=2):
    """Train and validate for ``epochs`` epochs, keeping the model with the lowest validation loss.

    This replaces the three almost identical loop cells of the original
    ``main.py`` (cross-entropy, focal loss and BCE).

    Args:
        loss_type: ``"ce"``, ``"focal"`` or ``"bce"`` (see module docstring).
        log_dir: TensorBoard folder (view with ``tensorboard --logdir logs``).
        model_path_template: path with ``{timestamp}`` and ``{epoch}`` fields,
            e.g. ``"saved_models/run_{timestamp}_epoch{epoch}.pt"``.
        criterion: loss module for ``"ce"`` (``nn.CrossEntropyLoss``) and ``"bce"`` (``nn.BCELoss``).
        weights: per-class weights tensor (alpha) for ``"focal"``.
        gamma: focusing factor for ``"focal"``.

    Returns:
        ``(best_vloss, best_model_path)``. Like the original, the whole model
        object is saved with ``torch.save(model, path)``.
    """
    if loss_type not in ("ce", "focal", "bce"):
        raise ValueError(f"Unknown loss_type {loss_type!r}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter(log_dir=log_dir)
    focal_loss = FocalLoss(gamma, alpha=weights) if loss_type == "focal" else None
    best_vloss = 1_000_000.
    best_model_path = None

    for epoch_number in range(epochs):
        print('EPOCH {}:'.format(epoch_number + 1))

        # Training pass, with gradient tracking on
        model.train(True)
        if loss_type == "ce":
            avg_loss = train_one_epoch(train_loader, device, optimizer, model, criterion, epoch_number, writer)
        elif loss_type == "focal":
            avg_loss = fl_train_one_epoch(train_loader, device, optimizer, model, epoch_number, writer, weights, gamma)
        else:
            avg_loss = binary_train_one_epoch(train_loader, device, optimizer, model, criterion, epoch_number, writer)

        # Validation pass: evaluation mode and no gradients (less memory)
        model.eval()
        running_vloss = 0.0
        with torch.no_grad():
            for i, (x, y) in enumerate(test_loader):
                x, y = x.to(device), y.to(device)
                voutputs = model(x.float())
                if loss_type == "ce":
                    vloss = criterion(voutputs, y.float())
                elif loss_type == "focal":
                    vloss = focal_loss(voutputs, y.float())
                else:
                    vloss = criterion(torch.sigmoid(voutputs), y.float())
                running_vloss += vloss

        avg_vloss = running_vloss / (i + 1)
        print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

        # Mean loss per batch for training and validation on the same chart
        writer.add_scalars('Training vs. Validation Loss',
                           {'Training': avg_loss, 'Validation': avg_vloss},
                           epoch_number + 1)
        writer.flush()

        # Save the model whenever the validation loss improves
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            best_model_path = model_path_template.format(timestamp=timestamp, epoch=epoch_number + 1)
            os.makedirs(os.path.dirname(best_model_path) or ".", exist_ok=True)
            torch.save(model, best_model_path)

    writer.close()
    return best_vloss, best_model_path
