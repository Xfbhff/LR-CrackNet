import torch.nn as nn
import torch.nn.functional as F
import torch
from torchsummary import summary
from model.NMA import EMA
class Con_Discriminator(nn.Module):

	def __init__(self, num_classes, ndf = 64):
		super(Con_Discriminator, self).__init__()

		self.conv1 = nn.Conv2d(num_classes+3, ndf, kernel_size=4, stride=2, padding=1)
		self.bn1 = nn.BatchNorm2d(ndf)
		self.att1 = EMA(ndf)
		self.conv2 = nn.Conv2d(ndf, ndf*2, kernel_size=4, stride=2, padding=1)
		self.bn2 = nn.BatchNorm2d(ndf*2)
		self.att2 = EMA(ndf*2)
		self.conv3 = nn.Conv2d(ndf*2, ndf*4, kernel_size=4, stride=2, padding=1)
		self.bn3 = nn.BatchNorm2d(ndf*4)
		self.att3 = EMA(ndf*4)
		self.conv4 = nn.Conv2d(ndf*4, ndf*8, kernel_size=4, stride=2, padding=1)
		self.bn4 = nn.BatchNorm2d(ndf*8)
		self.att4 = EMA(ndf*8)
		self.classifier = nn.Conv2d(ndf*8, 3, kernel_size=4, stride=2, padding=1)

		self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        
		# decoder:
		self.deconv1 = nn.ConvTranspose2d(ndf*8, ndf*4, kernel_size=4, stride=2, padding=1)
		self.bn3 = nn.BatchNorm2d(ndf*4)
		self.deconv2 = nn.ConvTranspose2d(ndf*8, ndf*2, kernel_size=4, stride=2, padding=1)
		self.bn2 = nn.BatchNorm2d(ndf*2)
		self.deconv3 = nn.ConvTranspose2d(ndf*4, ndf, kernel_size=4, stride=2, padding=1)
		self.bn1 = nn.BatchNorm2d(ndf)
		self.deconv4 = nn.ConvTranspose2d(ndf*2, 3, kernel_size=4, stride=2, padding=1)
		self.bn0 = nn.BatchNorm2d(3)
		self.sigmoid = nn.Sigmoid()


	def forward(self, x1, x2):
		x = torch.cat([x1, x2], 1)
		
		x1_conv = self.conv1(x)
		x1 = self.bn1(x1_conv)
		x1 = self.leaky_relu(x1)
		x1 = self.att1(x1)

		x2_conv = self.conv2(x1)
		x2 = self.bn2(x2_conv)
		x2 = self.leaky_relu(x2)
		x2 = self.att2(x2)

		x3_conv = self.conv3(x2)
		x3 = self.bn3(x3_conv)
		x3 = self.leaky_relu(x3)
		x3 = self.att3(x3)

		x4_conv = self.conv4(x3)        
		x4 = self.bn4(x4_conv)
		x4 = self.leaky_relu(x4)
		x4 = self.att4(x4)

		x5 = self.classifier(x4)

		xd_1_deconv = self.deconv1(x4) 	
		xd_1 = self.leaky_relu(self.bn3(xd_1_deconv))

		xd_2_in = torch.cat([x3, xd_1], 1) # -->(512, 40, 40)
		xd_2_deconv = self.deconv2(xd_2_in)
		xd_2 = self.leaky_relu(self.bn2(xd_2_deconv))

		xd_3_in = torch.cat([x2, xd_2], 1) # -->(256, 80, 80)
		xd_3_deconv = self.deconv3(xd_3_in)
		xd_3 = self.leaky_relu(self.bn1(xd_3_deconv))

		xd_4_in = torch.cat([x1, xd_3], 1) # -->(128, 160, 160)
		xd_4_deconv = self.deconv4(xd_4_in)
		xd_4 = self.leaky_relu(self.bn0(xd_4_deconv))

		de_out = self.sigmoid(xd_4)

		# print(torch.max(de_out))
		# print(torch.min(de_out))
		# x = self.up_sample(x)
		# print("x.shape is {}".format(x.shape))
		# x = self.sigmoid(x) 

		return x5, de_out, [x1_conv, x2_conv, x3_conv, x4_conv, xd_1_deconv, xd_2_deconv, xd_3_deconv, xd_4_deconv]



if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    imsize = 256
    print("1111")
    print(device)
    model = Con_Discriminator(num_classes = 3).to(device)
    summary(model, [(3, 320, 320), (3, 320, 320)])

	# model = Generator(3, 64, 3).to(device)
    # summary(model, (3, imsize, imsize))
    # model = Discriminator(6, 64, 1).to(device)
    # summary(model, [[3, imsize, imsize], [3, imsize, imsize]])
	# num_classes = 2
	# model = FCDiscriminator(2).to(device)
    
    # model = FCDiscriminator(3).to(device)
	# summary(model, [(3, imsize, imsize), (2, imsize, imsize)])
	# summary(model, [(3, 360, 640), (2, 360, 640)])
    # summary(model, [(10, 3, 320, 320), (10, 1, 320, 320)])

	# summary(model, (3 imsize, imsize))