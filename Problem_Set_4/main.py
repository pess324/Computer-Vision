import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import trimesh
import multiprocessing as mp
from tqdm import tqdm
from typing import Tuple


def normalize_disparity_map(disparity_map):
    '''Normalize disparity map for visualization 
    disparity should be larger than zero
    '''
    return np.maximum(disparity_map, 0.0) / (disparity_map.max() + 1e-10)


def visualize_disparity_map(disparity_map, gt_map, save_path=None):
    '''Visualize or save disparity map and compare with ground truth
    '''
    # Normalize disparity maps
    disparity_map = normalize_disparity_map(disparity_map)
    gt_map = normalize_disparity_map(gt_map)
    # Visualize or save to file
    if save_path is None:
        concat_map = np.concatenate([disparity_map, gt_map], axis=1)
        plt.imshow(concat_map, 'gray')
        plt.show()
    else:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        concat_map = np.concatenate([disparity_map, gt_map], axis=1)
        plt.imsave(save_path, concat_map, cmap='gray')


def task1_compute_disparity_map_simple(
    ref_img: np.ndarray,        # shape (H, W)
    sec_img: np.ndarray,        # shape (H, W)
    window_size: int, 
    disparity_range: Tuple[int, int],   # (min_disparity, max_disparity)
    matching_function: str      # can be 'SSD', 'SAD', 'normalized_correlation'
):
    '''Assume image planes are parallel to each other
    Compute disparity map using simple stereo system following the steps:
    1. For each row, scan all pixels in that row
    2. Generate a window for each pixel in ref_img
    3. Search for a disparity (d) within (min_disparity, max_disparity) in sec_img 
    4. Select the best disparity that minimize window difference between ref_img[row, col] and sec_img[row, col - d]
    '''
    rows, cols = ref_img.shape
    min_d, max_d = disparity_range
    disparity_map = np.zeros_like(ref_img, dtype=np.float32)

    for row in range(window_size, rows - window_size):
        for col in range(window_size, cols - window_size):
            ref_window = ref_img[row - window_size:row + window_size + 1,col - window_size:col + window_size + 1]
            best_disparity = 0
            min_cost = float('inf')
            for d in range(min_d, max_d + 1):
                sec_col = col - d
                if sec_col < window_size or sec_col >= cols - window_size:
                    continue
                sec_window = sec_img[row - window_size:row + window_size + 1,sec_col - window_size:sec_col + window_size + 1]
                if matching_function == 'SSD':
                    cost = np.sum((ref_window - sec_window) ** 2)
                elif matching_function == 'SAD':
                    cost = np.sum(np.abs(ref_window - sec_window))
                elif matching_function == 'normalized_correlation':
                    ref_normal = ref_window - np.mean(ref_window)
                    sec_normal = sec_window - np.mean(sec_window)
                    cost = -np.sum(ref_normal * sec_normal) / (np.sqrt(np.sum(ref_normal ** 2)) * np.sqrt(np.sum(sec_normal ** 2)) + 1e-6)
                if cost < min_cost:
                    min_cost = cost
                    best_disparity = d
                disparity_map[row, col] = best_disparity
    return disparity_map

def task1_simple_disparity(ref_img, sec_img, gt_map, img_name='tsukuba'):
    '''Compute disparity maps for different settings
    '''
    window_sizes = [7]  # Try different window sizes
    disparity_range = (0,16)  # Determine appropriate disparity range
    matching_functions = ['SSD']
    ''', 'SAD', 'normalized_correlation'] ''' # Try different matching functions
    
    disparity_maps = []
    
    # Generate disparity maps for different settings
    for window_size in window_sizes:
        for matching_function in matching_functions:
            print(f"Computing disparity map for window_size={window_size}, disparity_range={disparity_range}, matching_function={matching_function}")
            disparity_map = task1_compute_disparity_map_simple(
                ref_img, sec_img, 
                window_size, disparity_range, matching_function)
            disparity_maps.append((disparity_map, window_size, matching_function, disparity_range))
            dmin, dmax = disparity_range
            visualize_disparity_map(
                disparity_map, gt_map, 
                save_path=f"output/task1_{img_name}_{window_size}_{dmin}_{dmax}_{matching_function}.png")
    return disparity_maps


def task2_compute_depth_map(disparity_map, baseline, focal_length):
    '''Compute depth map by z = fB / (x - x')
    Note that a disparity less or equal to zero should be ignored (set to zero) 
    '''

    depth_map = np.zeros_like(disparity_map, dtype=np.float32)
    valid_mask = disparity_map > 0
    depth_map[valid_mask] = (focal_length * baseline) / disparity_map[valid_mask]
    return depth_map


def task2_visualize_pointcloud(
    ref_img: np.ndarray,        # shape (H, W, 3) 
    disparity_map: np.ndarray,  # shape (H, W)
    save_path: str = 'output/task2_tsukuba.ply'
):
    '''Visualize 3D pointcloud from disparity map following the steps:
    1. Calculate depth map from disparity
    2. Set pointcloud's XY as image's XY and and pointcloud's Z as depth
    3. Set pointcloud's color as ref_img's color
    4. Save pointcloud to ply files for visualizationh. We recommend to open ply file with MeshLab
    5. Adjust the baseline and focal_length for better performance
    6. You may need to cut some outliers for better performance
    '''
    baseline = 10
    focal_length = 10
    depth_map = task2_compute_depth_map(disparity_map, baseline, focal_length)
    H, W = depth_map.shape
    y_coords, x_coords = np.mgrid[0:H, 0:W]
    points = np.zeros((H * W, 3), dtype=np.float32)
    points[:, 0] = x_coords.ravel()
    points[:, 1] = y_coords.ravel()
    points[:, 2] = depth_map.ravel()

    colors = np.zeros((H * W, 3), dtype=np.uint8)
    colors[:, 0] = ref_img[:, :, 2].ravel()
    colors[:, 1] = ref_img[:, :, 1].ravel()
    colors[:, 2] = ref_img[:, :, 0].ravel()

    valid_depth_mask = depth_map.ravel() > 0

    valid_depths = depth_map.ravel()[valid_depth_mask]
    if len(valid_depths) > 0:
        depth_mean = np.mean(valid_depths)
        depth_std = np.std(valid_depths)
        depth_range_mask = (depth_map.ravel() > depth_mean - 3 * depth_std) & \
                           (depth_map.ravel() < depth_mean + 3 * depth_std)
    else:
        depth_range_mask = np.ones_like(valid_depth_mask)

    disparity_mask = disparity_map.ravel() > 0

    final_mask = valid_depth_mask & depth_range_mask & disparity_mask

    valid_points = points[final_mask]
    valid_colors = colors[final_mask]
    # Save pointcloud to ply file
    pointcloud = trimesh.PointCloud(points, colors)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pointcloud.export(save_path, file_type='ply')
    print(f"点云已保存: {save_path}, 点数: {len(valid_points)}")


def task3_compute_disparity_map_dp(ref_image, sec_image):
    # Dynamic programming stereo matching

    ref_image = ref_image / 255
    sec_image = sec_image / 255
    disparity_map = np.zeros_like(ref_image, dtype=np.float32)
    rows, cols = ref_image.shape
    max_disparity = 64
    window = 5
    Occlusion = 0.8

    for i in range(window, rows - window):
        # initialize Disparity Space Image
        disparity_space_image = np.full((cols, cols), 1e10)
        for left in range(window, cols - window):
            left_window = ref_image[i - window:i + window + 1, left - window:left + window + 1]
            for right in range(max(left - max_disparity, window), left + 1):
                right_window = sec_image[i - window:i + window + 1, right - window: right + window + 1]
                disparity_space_image[left][right] = np.sum((right_window - left_window) ** 2)

        # dynamic programming: find the least cost from (window, window) to (cols - window - 1, cols - window - 1)
        path = np.zeros_like(disparity_space_image)
        c = np.full_like(disparity_space_image, 1e10)

        # initialize first row and col
        for j in range(cols):
            c[j][0] = c[0][j] = j * Occlusion

        # start dynamic programming
        for x in range(1, cols):
            for y in range(1, cols):
                min1 = c[x - 1][y - 1] + disparity_space_image[x][y]
                min2 = c[x][y - 1] + Occlusion
                min3 = c[x - 1][y] + Occlusion
                c[x][y] = min(min1, min2, min3)
                if c[x][y] == min1:
                    path[x][y] = 1
                elif c[x][y] == min2:
                    path[x][y] = 2
                else:
                    path[x][y] = 3
        left = cols - 1
        right = np.argmin(c[cols - 1])

        # update disparity_map
        while left > 0:
            choice = path[left][right]
            if choice == 1:
                disparity_map[i][left] = left - right
                left -= 1
                right -= 1
            elif choice == 2:
                disparity_map[i][left] = left - right
                right -= 1
            elif choice == 3:
                disparity_map[i][left] = 0
                left -= 1
            else:
                break
                # occlusion filling
        for j in range(1, cols):
            if disparity_map[i][j] == 0:
                disparity_map[i][j] = disparity_map[i][j - 1]

    return disparity_map

def main(tasks): 
    
    # Read images and ground truth disparity maps
    moebius_img1 = cv2.imread("data/moebius1.png")
    moebius_img1_gray = cv2.cvtColor(moebius_img1, cv2.COLOR_BGR2GRAY)
    moebius_img2 = cv2.imread("data/moebius2.png")
    moebius_img2_gray = cv2.cvtColor(moebius_img2, cv2.COLOR_BGR2GRAY)
    moebius_gt = cv2.imread("data/moebius_gt.png", cv2.IMREAD_GRAYSCALE)

    tsukuba_img1 = cv2.imread("data/tsukuba1.jpg")
    tsukuba_img1_gray = cv2.cvtColor(tsukuba_img1, cv2.COLOR_BGR2GRAY)
    tsukuba_img2 = cv2.imread("data/tsukuba2.jpg")
    tsukuba_img2_gray = cv2.cvtColor(tsukuba_img2, cv2.COLOR_BGR2GRAY)
    tsukuba_gt = cv2.imread("data/tsukuba_gt.jpg", cv2.IMREAD_GRAYSCALE)
    
    # Task 0: Visualize cv2 Results
    if '0' in tasks:   
        # Compute disparity maps using cv2
        stereo = cv2.StereoBM.create(numDisparities=64, blockSize=15)
        moebius_disparity_cv2 = stereo.compute(moebius_img1_gray, moebius_img2_gray)
        visualize_disparity_map(moebius_disparity_cv2, moebius_gt)
        tsukuba_disparity_cv2 = stereo.compute(tsukuba_img1_gray, tsukuba_img2_gray)
        visualize_disparity_map(tsukuba_disparity_cv2, tsukuba_gt)
        
        if '2' in tasks:
            print('Running task2 with cv2 results ...')
            task2_visualize_pointcloud(tsukuba_img1, tsukuba_disparity_cv2, save_path='output/task2_tsukuba_cv2.ply')

    ######################################################################
    # Note. Running on moebius may take a long time with your own code   #
    # In this homework, you are allowed only to deal with tsukuba images #
    ######################################################################

    # Task 1: Simple Disparity Algorithm
    if '1' in tasks:
        print('Running task1 ...')
        disparity_maps = task1_simple_disparity(tsukuba_img1_gray, tsukuba_img2_gray, tsukuba_gt, img_name='tsukuba')
        
        #####################################################
        # If you want to run on moebius images,             #
        # parallelizing with multiprocessing is recommended #
        #####################################################
        # task1_simple_disparity(moebius_img1_gray, moebius_img2_gray, moebius_gt, img_name='moebius')
        
        if '2' in tasks:
            print('Running task2 with disparity maps from task1 ...')
            for (disparity_map, window_size, matching_function, disparity_range) in disparity_maps:
                dmin, dmax = disparity_range
                task2_visualize_pointcloud(
                    tsukuba_img1, disparity_map, 
                    save_path=f'output/task2_tsukuba_{window_size}_{dmin}_{dmax}_{matching_function}.ply')      
        
    # Task 3: Non-local constraints
    if '3' in tasks:
        print('----------------- Task 3 -----------------')
        tsukuba_disparity_dp = task3_compute_disparity_map_dp(tsukuba_img1_gray, tsukuba_img2_gray)
        visualize_disparity_map(tsukuba_disparity_dp, tsukuba_gt, save_path='output/task3_tsukuba.png')
        
        if '2' in tasks:
            print('Running task2 with disparity maps from task3 ...')
            task2_visualize_pointcloud(tsukuba_img1, tsukuba_disparity_dp, save_path='output/task2_tsukuba_dp.ply')

if __name__ == '__main__':
    # Set tasks to run
    parser = argparse.ArgumentParser(description='Homework 4')
    parser.add_argument('--tasks', type=str, default='0123')
    args = parser.parse_args()

    main(args.tasks)


def generate_pointcloud_from_cv_stereoBM():

    # 读取图像
    tsukuba_img1 = cv2.imread("data/tsukuba1.jpg")
    tsukuba_img1_gray = cv2.cvtColor(tsukuba_img1, cv2.COLOR_BGR2GRAY)
    tsukuba_img2 = cv2.imread("data/tsukuba2.jpg")
    tsukuba_img2_gray = cv2.cvtColor(tsukuba_img2, cv2.COLOR_BGR2GRAY)

    # 使用 OpenCV StereoBM 计算视差图
    stereo = cv2.StereoBM.create(numDisparities=64, blockSize=15)
    disparity_cv = stereo.compute(tsukuba_img1_gray, tsukuba_img2_gray)

    tsukuba_gt = cv2.imread("data/tsukuba_gt.jpg", cv2.IMREAD_GRAYSCALE)
    visualize_disparity_map(disparity_cv, tsukuba_gt,
                            save_path='output/cv_stereoBM_disparity.png')

    task2_visualize_pointcloud(
        tsukuba_img1,
        disparity_cv,
        save_path='output/pointcloud_cv_stereoBM.ply'
    )

    return disparity_cv


# 生成基于 OpenCV StereoBM 的点云
cv_disparity = generate_pointcloud_from_cv_stereoBM()