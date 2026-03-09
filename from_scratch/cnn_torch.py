import torch 
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self,in_channels:int,out_channels:int,stride=(1,1),filters=(3,3),bias=False,device='cpu'):
        '''
        Docstring for __init__
        
        :param units: no.of units
        :type units: int
        
        :param color_channels: no.of Color Channels that should  the smaples images contain  
        :type color_channels: int
        
        :param filters: kernel size | Default is (3,3)
        :type filters: tuple
        
        :param stride: step size | Default is (1,1)
        :type stride: tuple
        
        :param bias: bias needed  Default is False 
        :type bais : bool
        
        :param device: mention device if not Default is 'cpu'
        :type device : str
        
        :param input_shape: image input size ex:- (24,24) or (48,48) vice versa 
        :type input_shape : tuple
        
        
        '''
        
        super(CNN,self).__init__()
        
        self.color_channels = in_channels 
        self.bias = bias 
        self.out_channels = out_channels
        self.filters_num = filters 
        self.stride = stride
        self.device = device
        self.kernel = nn.Parameter(self.filter_layer(),requires_grad=True)
        self.bias__ = nn.Parameter(self.bias_(),requires_grad=True)



        # use this because it will generate uniform distribution between 0-1 torch.rand() 

    def filter_layer(self):
        '''
        #NOTE : kernel should be (no.of needed channels , no. of input image channels , filtershape[0], filtershape[1] )
            * why in_channels? :  no.of input channels kernel is needed beacuse (one kernel for each channels) 
            * why out_channels? : no. out input channels (one kernel for each no.of channels)(for capturing more hidden pattern)
        '''
        k = torch.empty(
            self.out_channels,
            self.color_channels,
            self.filters_num[0],
            self.filters_num[1],
            device=self.device,
            dtype=torch.float32,
            requires_grad=True,
        )
        nn.init.kaiming_normal_(k,mode='fan_in',nonlinearity='relu')
        return k

    def bias_(self):
        b = torch.zeros(self.out_channels,device=self.device,dtype=torch.float32,requires_grad=True)
        nn.init.zeros_(b)
        return b
    
    def calc_featuremap(self,img):
        '''
        # NOTE img should have shape -> [batch_size or smaple size, channels , Height , width]        
        # NOTE k should have shape -> [units or out_features , channels in , kernel hight , kernel width ] 
        '''
        
        c_out,c_in,kH,kW = self.kernel.shape
        patches = img.unfold(2, kH, self.stride[0]).unfold(3, kW, self.stride[1])
        
        B,channels,img_H,img_W,K_H,K_W = patches.shape
        assert channels == c_in, f"input channels ({channels}) != kernel channels ({c_in})"
        
        '''# NOTE:* 0 axis = batches , 2 axis = image height , 3 axis = image width , 
                *  1 axis = image channels 
                * 4,5 axis = kernel_Height and kernel Width'''
        
        '''NOTE : changing axis or placing axis to their place 
                * (B, H_out, W_out, C, kH, kW)'''
        patches = patches.permute(0,2,3,1,4,5)
        
        #NOTE :now 0 axis = batch_size , 1,2 axis = iamge height,Width 3rd axis = number of channels , 4,5  axis = kernel Height,Weight  
        
        
        '''
        NOTE why making pathces flat ? : for making dot product possible without it it will 
                definetly cause the dimension error
                # for avoiding dimension error by making (batch_size,C*H*W) where C is input image color channels H is img height and W is img width
                
                # How it avoids dimension error :
                *for example img_input.shape = (10,1,8,8)
                * after doing sliding window opreation(kernel dot product)
                *it has shape(after sliding) -> (10 * 6 * 6 , 1 * 3 * 3)
                * Each row represents:
                    - One spatial patch (3×3 region) from one image.
            >>After(for input img shape  (10,1,8,8) with kernel = 3, stride =1, padding = 0):
                *patches = img.unfold(2,3,1).unfold(3,3,1)
                *Shape:
                *(10, 1, 6, 6, 3, 3)
                *Meaning:
                *6×6 = number of spatial positions
                *3×3 = size of each spatial patch
                *So:
                *Each of those 6×6 positions contains:
                *One 3×3 spatial patch
                *6 row , 6 col , with containing (3 * 3) patch  for 6 times
        '''
        patches_flat = patches.reshape(-1,patches.size(3)*patches.size(4)*patches.size(5))
        
        
        '''
        NOTE why reshape ? : becasue without reshape it will cause shape error , for avoiding error 
        '''
        k_flat = self.kernel.reshape(self.out_channels,-1)
        
        
        '''
        NOTE : if bias is enabled the then give bias otherwise just do linear transformation without bias 
        '''
        if self.bias:
            f_map = patches_flat @ k_flat.T + self.bias__
        else:
            f_map = patches_flat @ k_flat.T
        
        ''' NOTE :
        restoring spatial layout -> (B, out_channels, H_out, W_out) other wise this cause dim error
        
        NOTE: (why .contiguous() ? : # permute():
        * Changes the order of dimensions
        * BUT does NOT rearrange data in memory
        * It only changes how PyTorch interprets the strides)
        #So after permute:
        * Shape is correct 
        * BUG  Memory layout is not continuous anymore 
        
        # A tensor is contiguous when:
        * Its elements are stored sequentially in memory in row-major order.
        
        #  this cause error (RuntimeError: view size is not compatible with input tensor's size and stride)
        
        #f_map = f_map.contiguous()
        It:
        * Reorganizes memory physically
        * Makes tensor continuous again
        * Keeps shape same
        * Fixes stride layout
        >> Now view() works safely.
        '''
        f_map = f_map.view(B,img_H,img_W,self.out_channels).permute(0,3,1,2).contiguous()
        # print(f'fmap shape : {f_map.shape}')
        return f_map
    
        
    def forward(self,x):
        img = self.calc_featuremap(x)
        return img
    