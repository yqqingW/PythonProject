# src/utils.py
import random, os, math
import numpy as np, torch

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic flags if desired (may slow down)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

def save_model(model, optimizer, path, epoch, scheduler=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {"model":model.state_dict(), "opt":optimizer.state_dict(), "epoch":epoch}
    if scheduler is not None:
        state["scheduler"]=scheduler.state_dict()
    torch.save(state, path)

def load_model(model, optimizer, path, device='cpu'):
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["opt"])
    return state
