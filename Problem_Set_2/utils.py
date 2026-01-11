import numpy as np
import math
FEATURE_MATCHING_THRESHOLD=0.2
def cross_correlation_2d(image_array,kernel):
    if len(image_array.shape) == 2:
        h1, w1 = image_array.shape
        c = 1
        image_3d = image_array[:, :, np.newaxis]
    else:
        h1, w1, c = image_array.shape
        image_3d = image_array
    h2, w2 = kernel.shape
    output = np.zeros((h1, w1, c))
    for channel in range(c):
        single_channel = image_3d[:, :, channel]
        padded_image = np.zeros((h1 + h2 - 1, w1 + w2 - 1))
        padded_image[(h2 // 2):(h2 // 2 + h1), (w2 // 2):(w2 // 2 + w1)] = single_channel

        for i in range(h1):
            for j in range(w1):
                matrix = padded_image[i:i + h2, j:j + w2]
                output[i, j, channel] = np.sum(matrix * kernel)
    if len(image_array.shape) == 2:
        return output[:, :, 0]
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


def rgb_to_gray(img):
    if len(img.shape) == 3:
        gray_image = np.mean(img, axis=2).astype(np.float64)
    else:
        gray_image = img
    return gray_image


