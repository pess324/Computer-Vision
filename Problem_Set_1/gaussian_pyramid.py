import numpy as np
import math
from PIL import Image

def cross_correlation_2d(image_array,kernel):
    h1,w1,c=image_array.shape
    h2,w2=kernel.shape
    output = np.zeros((h1, w1, c))
    for channel in range(c):
        single_channel=image_array[:,:,channel]
        padded_image=np.zeros((h1+h2-1,w1+w2-1))
        padded_image[(h2//2):(h2//2+h1),(w2//2):(w2//2+w1)]=single_channel

        for i in range(h1):
            for j in range(w1):
                matrix=padded_image[i:i+h2,j:j+w2]
                output[i,j,channel]=np.sum(matrix*kernel)
    return output

def convolve_2d(image_array,kernel):
    new_kernel=np.flip(kernel)
    return cross_correlation_2d(image_array,new_kernel)

def gaussian_blur_kernel_2d(size,sigma):
    center=size//2
    x,y=np.meshgrid(np.arange(-center,center+1),np.arange(-center,center+1))
    constant=1/(2*math.pi*sigma**2)
    kernel=constant*np.exp(-(x**2+y**2)/(2*sigma**2))
    kernel=kernel/np.sum(kernel)
    return kernel

def gaussian_blur(image_array,size,sigma):
    kernel=gaussian_blur_kernel_2d(size,sigma)
    gaussian_image=convolve_2d(image_array,kernel)
    return gaussian_image

def low_pass(image_array,size,sigma):
    return gaussian_blur(image_array,size,sigma)

def image_subsampling(image_array):
    h,w,c=image_array.shape
    row_id=np.arange(0,h,2)
    col_id=np.arange(0,w,2)
    new_image=image_array[row_id,:,:]
    new_image=new_image[:,col_id,:]
    return new_image

def build_gaussian_pyramid(image_array,size,sigma):
    pyramid=[image_array]
    current_image=image_array.copy()
    for i in range(4):
        current_image=image_subsampling(gaussian_blur(current_image,size,sigma))
        pyramid.append(current_image)
    return pyramid

def main():
    input_path="landscape.jpg"
    image=Image.open(input_path)
    image_array=np.array(image)

    size=5
    sigma=1.0

    pyramid=build_gaussian_pyramid(image_array,size,sigma)

    for i,layer in enumerate(pyramid):
        layer_image=Image.fromarray(np.uint8(np.clip(layer,0,255)))
        out_path=f'pyramid_layer_{i}.jpg'
        layer_image.save(out_path)
        print(f"Save {i}")

if __name__=="__main__":
    main()