import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class AtariNetDQN(nn.Module):
    def __init__(self, num_classes=4, init_weights=True):
        super(AtariNetDQN, self).__init__()
        
        # DQN
        self.cnn = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4),
                                        nn.ReLU(True),
                                        nn.Conv2d(32, 64, kernel_size=4, stride=2),
                                        nn.ReLU(True),
                                        nn.Conv2d(64, 64, kernel_size=3, stride=1),
                                        nn.ReLU(True)
                                        )
        self.advantage = nn.Sequential(nn.Linear(7*7*64, 512),
                                        nn.ReLU(True),
                                        nn.Linear(512, num_classes)
                                        )
        
        '''
        # Enduro
        self.cnn = nn.Sequential(nn.Conv2d(1, 32, kernel_size=8, stride=4), 
                                        nn.ReLU(True), 
                                        nn.Conv2d(32, 64, kernel_size=4, stride=2),
                                        nn.ReLU(True),
                                        nn.Conv2d(64, 64, kernel_size=3, stride=1),
                                        nn.ReLU(True)
                                        )
        self.classifier = nn.Sequential(nn.Linear(22*16*64, 512),
                                        nn.ReLU(True),
                                        nn.Linear(512, num_classes)
                                        )
        '''
        '''
         # Dueling DQN
        self.cnn = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4),
                                        nn.ReLU(True),
                                        nn.Conv2d(32, 64, kernel_size=4, stride=2),
                                        nn.ReLU(True),
                                        nn.Conv2d(64, 64, kernel_size=3, stride=1),
                                        nn.ReLU(True)
                                        )
        self.advantage = nn.Sequential(nn.Linear(7*7*64, 512),
                                        nn.ReLU(True),
                                        nn.Linear(512, num_classes)
                                        )
        
        
        self.value  = nn.Sequential(nn.Linear(7*7*64, 512),
                                         nn.ReLU(True),
                                         nn.Linear(512, 1)
                                        )
        
        '''
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        
        # DQN
        x = x.float() / 255.
        x = self.cnn(x)
        x = torch.flatten(x, start_dim=1)
        a = self.advantage(x)
        return a
        
        '''
        # dueling DQN
        x = x.float() / 255.
        x = self.cnn(x)
        x = torch.flatten(x, start_dim=1)
        a = self.advantage(x)
        v = self.value(x)
        return a+a.mean(dim=1, keepdim=True)+v
        '''
        '''
        #enduro
        x = torch.tensor(x, dtype=torch.float).cuda()
        x = x / 255.
        #print(x.shape)
        if len(x.shape) == 3:
            x = x[None,:,:,:]
        #print(x.shape)
        x = x.mean(dim=3)
        #print(x.shape)
        x = x[:,:,:,None]
        #print(x.shape)
        x = x.permute(0, 3, 1, 2) #因為 Conv2D channel 要在第一個 dim，所以做轉換     
        # (batch_size, 64, 22, 16) v
        x = self.cnn(x)
        # (batch_size, 22*16*64) v
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x)
        return x
        '''
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0.0)

