import torch
import torch.nn.functional as F
x = torch.rand(4, 2,device='cuda:0',dtype=torch.float32)

w = torch.rand(2, 2,device='cuda:0',dtype=torch.float32)

# W col split | X broadcast --->  allgather
 
# w0,w1 = w.chunk(2,dim=1)
# y1 = F.gelu(x @ w)
# y2 = torch.cat([F.gelu(x @ w0),F.gelu(x @ w1)],dim=1)
# Match !! (y1, y2)

#row split | X scatter  --->.  All reduce 

w0,w1 = w.chunk(2,dim=0)
x0,x1 = x.chunk(2,dim=1)

y1= F.gelu(x @ w)
print(y1)
y2 = F.gelu(x0 @ w0) + F.gelu(x1 @ w1)
print(y2)
# MisMatch. !!!  
torch.testing.assert_close(y1, y2)
print("Outputs are close!")


# Forward stage.  Linear -- gelu --- Linear
# four combine 
# [row split, row split] X (gelu(x1+x2) != gelu(x))
# [col split, col split] X broadcast -- allgather  -- broadcast -- allgather (4 times communications)
# [row split, col split] X (gelu(x1+x2) != gelu(x))
# [col split, row split] O scatter --- Allreduce 
