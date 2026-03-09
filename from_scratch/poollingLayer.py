import torch 
import torch.nn as nn
import torch.nn.functional as f

class Pooling:
    def __init__(self):
        super().__init__()
        
        
    #FIXME : have to fix avg_pooling according to torch and user input 
    def avg_pooling(self,x,input_shape):
        H,W = input_shape
        feature_map = torch.zeros((H-2,W-2),device=self.device)
        for i in range(H-2):
            for j in range(W-2):
                batch = x[i:i+3,j:j+3]
                feature_map[i,j] = torch.sum(batch) / 9
        return feature_map
    
    def max_pooling(self,x,input_shape):
        H,W = input_shape
        feature_map = torch.zeros(size=(H-2,W-2),device=self.device)
        for i in range(H-2):
            for j in range(W-2):
                batch = x[i:i+3,j:j+3]
                feature_map[i,j] = torch.max(batch)
        return feature_map
