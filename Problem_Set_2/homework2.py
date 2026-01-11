# This is a raw framework for image stitching using Harris corner detection.
# For libraries you can use modules in numpy, scipy, cv2, os, etc.
import numpy as np
from scipy import ndimage, spatial
import cv2
from os import listdir
import matplotlib.pyplot as plt
from utils import convolve_2d,gaussian_blur,rgb_to_gray
import math
import time
import random
from scipy.ndimage import maximum_filter
from random import sample
IMGDIR = 'Problem2Images'

def gradient_x(img):
    # convert img to grayscale
    # should we use int type to calclate gradient?
    # should we conduct some pre-processing to remove noise? which kernel should we pply?
    # which kernel should we choose to calculate gradient_x?
    # TODO
    img=rgb_to_gray(img)
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)
    grad_x= convolve_2d(img, sobel_x)
    return grad_x

def gradient_y(img):
    # TODO
    img=rgb_to_gray(img)
    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float32)
    grad_y = convolve_2d(img, sobel_y)
    return grad_y

def harris_response(img, alpha, win_size):
    # In this function you are going to claculate harris response R.
    # Please refer to 04_Feature_Detection.pdf page 32 for details. 
    # You have to discover how to calculate det(M) and trace(M), and
    # remember to smooth the gradients. 
    # Avoid using too much "for" loops to speed up.
    # TODO
    I_x=gradient_x(img)
    I_y=gradient_y(img)
    Ix2=I_x*I_x
    Iy2=I_y*I_y
    Ixy=I_x*I_y
    A=gaussian_blur(Ix2,win_size,1)
    B=gaussian_blur(Ixy,win_size,1)
    C=gaussian_blur(Iy2, win_size, 1)
    det_M=A*C-B*B
    tr_M=A+C
    R=det_M-alpha*(tr_M**2)
    return R

def corner_selection(R, thresh, min_dist):
    # non-maximal suppression for R to get R_selection and transform selected corners to list of tuples
    # hint: 
    #   use ndimage.maximum_filter()  to achieve non-maximum suppression
    #   set those which aren’t **local maximum** to zero.
    # TODO
    pix=[]
    local_max=maximum_filter(R,min_dist*2+1,mode='reflect')
    corner_list=(R==local_max)&(R>=thresh)
    y, x = np.where(corner_list)
    for i in range(len(x)):
        pix.append((x[i], y[i]))
    return pix

def histogram_of_gradients(img, pix):
    # no template for coding, please implement by yourself.
    # You can refer to implementations on Github or other websites
    # Hint: 
    #   1. grad_x & grad_y
    #   2. grad_dir by arctan function
    #   3. for each interest point, choose m*m blocks with each consists of m*m pixels
    #   4. I divide the region into n directions (maybe 8).
    #   5. For each blocks, calculate the number of derivatives in those directions and normalize the Histogram. 
    #   6. After that, select the prominent gradient and take it as principle orientation.
    #   7. Then rotate it’s neighbor to fit principle orientation and calculate the histogram again. 
    # TODO
    windows_size=16
    half_window=8
    cell_size=4
    num_bins=8
    bin_width=45
    if len(img.shape)==3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    I_x = gradient_x(img)
    I_y = gradient_y(img)
    magnitude=np.sqrt(I_x**2+I_y**2)
    To_angle=np.arctan2(I_y,I_x)*180/math.pi
    To_angle=np.where(To_angle<0,To_angle+360,To_angle)
    features=[]
    for t in pix:
        x,y=t
        if(x-half_window<0 or x+half_window>=img.shape[1] or y-half_window<0 or y+half_window>=img.shape[0]):
            feature_vector=np.zeros(128)
            features.append(feature_vector)
            continue
        x_start, x_end = x - half_window, x + half_window
        y_start, y_end = y - half_window, y + half_window
        window_mag=magnitude[y_start:y_end+1,x_start:x_end+1]
        window_ang=To_angle[y_start:y_end+1,x_start:x_end+1]
        descriptor=[]
        for cell_y in range(0,windows_size,cell_size):
            for cell_x in range(0,windows_size,cell_size):
                cell_mag=window_mag[cell_y:cell_y+cell_size,cell_x:cell_x+cell_size]
                cell_ang=window_ang[cell_y:cell_y+cell_size,cell_x:cell_x+cell_size]
                cell_his=np.zeros(num_bins)
                for i in range(cell_size):
                    for j in range(cell_size):
                        mag_val=cell_mag[i,j]
                        ang_val=cell_ang[i,j]
                        bin_idx=int(ang_val/45)%num_bins
                        cell_his[bin_idx]+=mag_val
                descriptor.extend(cell_his)
        feature_vector=np.array(descriptor)
        norm=np.linalg.norm(feature_vector)
        if norm>0:
            feature_vector=feature_vector/norm
        features.append(feature_vector)
    return np.array(features)

def feature_matching(img_1, img_2):
    R1 = harris_response(img_1, 0.04, 9)
    R2 = harris_response(img_2, 0.04, 9)
    cor1 = corner_selection(R1, 0.01*np.max(R1), 5)
    cor2 = corner_selection(R2, 0.01*np.max(R1), 5)
    fea1 = histogram_of_gradients(img_1, cor1)
    fea2 = histogram_of_gradients(img_2, cor2)
    dis = spatial.distance.cdist(fea1, fea2, metric='euclidean')
    threshold = 0.6
    pixels_1 = []
    pixels_2 = []
    p1, p2 = np.shape(dis)
    if p1 < p2:
        for p in range(p1):
            dis_min = np.min(dis[p])
            pos = np.argmin(dis[p])
            dis[p][pos] = np.max(dis)
            if dis_min/np.min(dis[p]) <= threshold:
                pixels_1.append(cor1[p])
                pixels_2.append(cor2[pos])
                dis[:, pos] = np.max(dis)

    else:
        for p in range(p2):
            dis_min = np.min(dis[:, p])
            pos = np.argmin(dis[:, p])
            dis[pos][p] = np.max(dis)
            if dis_min/np.min(dis[:, p]) <= threshold:
                pixels_2.append(cor2[p])
                pixels_1.append(cor1[pos])
                dis[pos] = np.max(dis)
    min_len = min(np.shape(cor1)[0], np.shape(cor2)[0])
    rate = np.shape(pixels_1)[0]/min_len
    #assert rate >= 0.03, "Fail to Match!"
    return pixels_1, pixels_2

def test_matching():    
    img_1 = cv2.imread(f'{IMGDIR}/panoramas/my/my4.jpg')
    img_2 = cv2.imread(f'{IMGDIR}/panoramas/my/my5.jpg')

    img_gray_1 = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
    img_gray_2 = cv2.cvtColor(img_2, cv2.COLOR_BGR2GRAY)

    pixels_1, pixels_2 = feature_matching(img_1, img_2)

    H_1, W_1 = img_gray_1.shape
    H_2, W_2 = img_gray_2.shape

    img = np.zeros((max(H_1, H_2), W_1 + W_2, 3))
    img[:H_1, :W_1, (2, 1, 0)] = img_1 / 255
    img[:H_2, W_1:, (2, 1, 0)] = img_2 / 255
    
    plt.figure(figsize=(20, 10), dpi=300)
    plt.imshow(img)

    N = len(pixels_1)
    for i in range(N):
        x1, y1 = pixels_1[i]
        x2, y2 = pixels_2[i]
        plt.plot([x1, x2+W_1], [y1, y2])

    # plt.show()
    plt.savefig('test4.jpg')

def compute_homography(pixels_1, pixels_2):
    # compute the best-fit homography using the Singular Value Decomposition (SVD)
    # homography matrix is a (3,3) matrix consisting rotation, translation and projection information.
    # consider how to form matrix A for U, S, V = np.linalg.svd((np.transpose(A)).dot(A))
    # homo_matrix = np.reshape(V[np.argmin(S)], (3, 3))
    # TODO
    n=len(pixels_1)
    A=[]
    for i in range(n):
        x1,y1=pixels_1[i]
        x2,y2=pixels_2[i]
        A.append([x1,y1,1,0,0,0,-x2*x1,-x2*y1,-x2])
        A.append([0,0,0,x1,y1,1,-y2*x1,-y2*y1,-y2])
    U,S,V=np.linalg.svd((np.transpose(A)).dot(A))
    homo_matrix=np.reshape(V[np.argmin(S)], (3, 3))
    homo_matrix /= homo_matrix[2, 2]
    return homo_matrix.astype(np.float32)


def align_pair(pixels_1, pixels_2):
    base_threshold = 5.0
    iterations = 2000
    n = len(pixels_1)
    est_homo = None
    best_inlier_indices = []
    max_inlier_count = 0
    for iteration in range(iterations):
        indices = random.sample(range(n), 4)
        sample_1 = [pixels_1[i] for i in indices]
        sample_2 = [pixels_2[i] for i in indices]
        h = compute_homography(sample_1, sample_2)
        current_inliers = []
        for j in range(n):
            curr_1 = pixels_1[j]
            curr_2 = pixels_2[j]
            homo = np.array([curr_1[0], curr_1[1], 1.0])
            transform = h @ homo
            if abs(transform[2]) > 1e-8:
                transform = transform / transform[2]
                dis = np.sqrt((transform[0] - curr_2[0]) ** 2 + (transform[1] - curr_2[1]) ** 2)
                if dis < base_threshold:
                    current_inliers.append(j)
        inlier_count = len(current_inliers)
        if inlier_count > max_inlier_count:
            max_inlier_count = inlier_count
            best_inlier_indices = current_inliers
            est_homo = h
    inlier_1 = [pixels_1[i] for i in best_inlier_indices]
    inlier_2 = [pixels_2[i] for i in best_inlier_indices]
    est_homo = compute_homography(inlier_1, inlier_2)
    return est_homo

def stitch_blend(img_1, img_2, est_homo):
    # hint: 
    # First, project four corner pixels with estimated homo-matrix
    # and converting them back to Cartesian coordinates after normalization.
    # Together with four corner pixels of the other image, we can get the size of new image plane.
    # Then, remap both image to new image plane and blend two images using Alpha Blending.
    h1, w1, d1 = np.shape(img_1)  # d=3 RGB
    h2, w2, d2 = np.shape(img_2)
    p1 = est_homo.dot(np.array([0, 0, 1]))
    p2 = est_homo.dot(np.array([0, h1, 1]))
    p3 = est_homo.dot(np.array([w1, 0, 1]))
    p4 = est_homo.dot(np.array([w1, h1, 1]))
    p1 = np.int16(p1 / p1[2])
    p2 = np.int16(p2 / p2[2])
    p3 = np.int16(p3 / p3[2])
    p4 = np.int16(p4 / p4[2])
    x_min = min(0, p1[0], p2[0], p3[0], p4[0])
    x_max = max(w2, p1[0], p2[0], p3[0], p4[0])
    y_min = min(0, p1[1], p2[1], p3[1], p4[1])
    y_max = max(h2, p1[1], p2[1], p3[1], p4[1])
    x_range = np.arange(x_min, x_max + 1, 1)
    y_range = np.arange(y_min, y_max + 1, 1)
    x, y = np.meshgrid(x_range, y_range)
    x = np.float32(x)
    y = np.float32(y)
    homo_inv = np.linalg.pinv(est_homo)
    trans_x = homo_inv[0, 0] * x + homo_inv[0, 1] * y + homo_inv[0, 2]
    trans_y = homo_inv[1, 0] * x + homo_inv[1, 1] * y + homo_inv[1, 2]
    trans_z = homo_inv[2, 0] * x + homo_inv[2, 1] * y + homo_inv[2, 2]
    trans_x = trans_x / trans_z
    trans_y = trans_y / trans_z
    est_img_1 = cv2.remap(img_1, trans_x, trans_y, cv2.INTER_LINEAR)
    est_img_2 = cv2.remap(img_2, x, y, cv2.INTER_LINEAR)
    alpha1 = cv2.remap(np.ones(np.shape(img_1)), trans_x,
                       trans_y, cv2.INTER_LINEAR)
    alpha2 = cv2.remap(np.ones(np.shape(img_2)), x, y, cv2.INTER_LINEAR)
    alpha = alpha1 + alpha2
    alpha[alpha == 0] = 2
    alpha1 = alpha1 / alpha
    alpha2 = alpha2 / alpha
    est_img = est_img_1 * alpha1 + est_img_2 * alpha2
    return est_img

def generate_panorama(ordered_img_seq):
    len_ = np.shape(ordered_img_seq)[0]
    mid = int(len_ / 2)  # middle anchor
    i = mid - 1
    j = mid + 1
    principle_img = ordered_img_seq[mid]
    while (j < len_):
        pixels1, pixels2 = feature_matching(ordered_img_seq[j], principle_img)
        if len(pixels1)<4:
            print("第",j,"张图像不匹配")
            j=j+1
            continue
        homo_matrix = align_pair(pixels1, pixels2)
        principle_img = stitch_blend(
            ordered_img_seq[j], principle_img, homo_matrix)
        principle_img = np.uint8(principle_img)
        j = j + 1
    while (i >= 0):
        pixels1, pixels2 = feature_matching(ordered_img_seq[i], principle_img)
        if len(pixels1)<4:
            print("第",i,"张图像不匹配")
            i=i-1
            continue
        homo_matrix = align_pair(pixels1, pixels2)
        principle_img = stitch_blend(
            ordered_img_seq[i], principle_img, homo_matrix)
        principle_img = np.uint8(principle_img)
        i = i - 1
    est_pano = principle_img
    return est_pano

if __name__ == '__main__':
    # make image list
    # call generate panorama and it should work well
    # save the generated image following the requirements
    test_matching()
    
    # an example
    img_1 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn00.jpg')
    img_2 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn01.jpg')
    img_3 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn02.jpg')
    img_4 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn03.jpg')
    img_5 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn04.jpg')
    img_list=[]
    img_list.append(img_1)
    img_list.append(img_2)
    img_list.append(img_3)
    img_list.append(img_4)
    img_list.append(img_5)
    pano = generate_panorama(img_list)
    cv2.imwrite("outputs/panorama_5.jpg", pano)
