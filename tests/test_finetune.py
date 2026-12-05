import torch
from v4.finetune import PatientNet

def test_photo_pooling_invariant_to_order_and_padding():
    torch.set_num_threads(2);torch.manual_seed(3)
    for attention in [False,True]:
        net=PatientNet(colour_dim=5,attention=attention,pretrained=False).eval()
        maps=torch.randn(1,3,320,5,5);mask=torch.tensor([[True,True,False]]);tab=torch.randn(1,9)
        with torch.no_grad():
            a=net(maps,mask,tab)
            b=net(maps[:,[1,0,2]],mask[:,[1,0,2]],tab)
            other=maps.clone();other[:,2]*=100
            c=net(other,mask,tab)
        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(a,c,atol=1e-5,rtol=1e-5)
