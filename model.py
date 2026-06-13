import torch
import torch.nn as nn
import torch.nn.functional as F


# This is a simple feed forward neural network with 3 layers
# It takes as parameters the legth of the input and when run a singlr raw logit is outputed
class simple_multi_dimensional_cnn(nn.Module):
    def __init__(self,input_len, channels, hist_param_list, return_embedding = False):
        super(simple_multi_dimensional_cnn, self).__init__()
        self.input_len = input_len
        self.channels = channels
        self.return_embedding = return_embedding
        self.hist_param_list = hist_param_list
        kh, sh, ph = self.hist_param_list


        def compute_tensor_dim_after_convolution(width, kernel_size, stride, padding):
            import math
            W_out = math.floor((width + 2 * padding - kernel_size) / stride + 1)
            return (W_out)

        def x_after_conv(len, param_list, pool_param_list):
            xl_ac = compute_tensor_dim_after_convolution(compute_tensor_dim_after_convolution(len, *param_list), *pool_param_list)
            xl_ac = compute_tensor_dim_after_convolution(compute_tensor_dim_after_convolution(xl_ac,param_list[0] // 2, param_list[1], param_list[2]), *pool_param_list)
            xl_ac = compute_tensor_dim_after_convolution(compute_tensor_dim_after_convolution(xl_ac, param_list[0] // 2, param_list[1], param_list[2]), *pool_param_list)
            return(xl_ac)
        
        xl_ac = x_after_conv(len = self.input_len, param_list=self.hist_param_list, pool_param_list=[4,2,0])

        self.conv1 = nn.Conv1d(in_channels=channels, out_channels=channels * 2, kernel_size=kh, stride=sh, padding=ph) # In [bs, 5, 5000]
        self.conv2 = nn.Conv1d(in_channels=channels * 2, out_channels=channels * 4, kernel_size=kh // 2, stride=sh, padding=ph)
        self.conv3 = nn.Conv1d(in_channels=channels * 4, out_channels=channels * 8, kernel_size=kh // 2, stride=sh, padding=ph) # Out [bs, 40, 5000]

        # Max pooling layer
        self.pool = nn.MaxPool1d(kernel_size=4, stride=2, padding=0)
        self.pool2 = nn.MaxPool1d(kernel_size=4, stride=2, padding=0)#
        self.pool3 = nn.MaxPool1d(kernel_size=4, stride=2, padding=0)#


        ### Batch normalization layers
        # For convolution layers for histone modifications
        self.convbn1 = nn.BatchNorm1d(self.channels * 2)
        self.convbn2 = nn.BatchNorm1d(self.channels * 4)
        self.convbn3 = nn.BatchNorm1d(self.channels * 8)   

        self.fc1 = nn.Linear(xl_ac * channels * 8, xl_ac * channels * 8 // 2)
        self.fc2 = nn.Linear(xl_ac * channels * 8 // 2, xl_ac * channels * 8 // 4)
        self.fc3 = nn.Linear(xl_ac * channels * 8 // 4, 1)

        self.fcbn1 = nn.BatchNorm1d( xl_ac * channels * 8 // 2 )
        self.fcbn2 = nn.BatchNorm1d( xl_ac * channels * 8 // 4 )
        
        
    def forward(self, x):

        def wide_block(x):
            x = self.pool( F.relu( self.convbn1( self.conv1(x) ) ) )  
            x = self.pool2( F.relu( self.convbn2( self.conv2(x) ) ) )
            x = self.pool3( F.relu( self.convbn3(self.conv3(x)) ) )  
            return(x)
        
        x = wide_block(x)
        x = x.view(x.size(0), -1)
        x = F.relu( self.fcbn1( self.fc1( x ) ) )
        
        x = F.relu( self.fcbn2( self.fc2( x ) ) )
        x_embed = x.clone()
        x = self.fc3( x )
        if self.return_embedding:

            return(x, x_embed)
        else:
            return(x)
