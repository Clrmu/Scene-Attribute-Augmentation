import numpy as np
import torch
import ot
from scipy.spatial import KDTree
from tqdm import tqdm
import time
import imageio
import numpy as np
from scene import Scene
import os
import cv2
import trimesh
from os import makedirs
import torchvision
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args, ModelHiddenParams,OptimizationParams 
from scene.gaussian_model import GaussianModel
from utils.anchor_utils import visualize_correspondences, visualize_correspondence_differences, analyze_correspondence_statistics
import random

def filter_ot_correspondences_by_distance(source_points, target_points, 
                                                   ot_src_to_edi, ot_edi_to_src,
                                                   np_src_to_edi, np_edi_to_src, 
                                                   distance_threshold=0.8):
    filtered_src_to_edi = np.copy(ot_src_to_edi)
    filtered_edi_to_src = np.copy(ot_edi_to_src)
    
    src_indices = np.arange(len(source_points))
    valid_src_mask = (ot_src_to_edi >= 0) & (ot_src_to_edi < len(target_points))
    valid_src_indices = src_indices[valid_src_mask]
    valid_edi_indices = ot_src_to_edi[valid_src_mask]
    
    if len(valid_src_indices) > 0:
        src_to_edi_distances = np.linalg.norm(
            source_points[valid_src_indices] - target_points[valid_edi_indices], 
            axis=1
        )
        
        exceed_mask = src_to_edi_distances > distance_threshold
        replace_src_indices = valid_src_indices[exceed_mask]
        
        filtered_src_to_edi[replace_src_indices] = np_src_to_edi[replace_src_indices]
        src_to_edi_replacements = np.sum(exceed_mask)
    else:
        src_to_edi_replacements = 0
    
    edi_indices = np.arange(len(target_points))
    valid_edi_mask = (ot_edi_to_src >= 0) & (ot_edi_to_src < len(source_points))
    valid_edi_indices = edi_indices[valid_edi_mask]
    valid_src_indices = ot_edi_to_src[valid_edi_mask]
    
    if len(valid_edi_indices) > 0:
        edi_to_src_distances = np.linalg.norm(
            target_points[valid_edi_indices] - source_points[valid_src_indices], 
            axis=1
        )
        
        exceed_mask = edi_to_src_distances > distance_threshold
        replace_edi_indices = valid_edi_indices[exceed_mask]
        
        filtered_edi_to_src[replace_edi_indices] = np_edi_to_src[replace_edi_indices]
        edi_to_src_replacements = np.sum(exceed_mask)
    else:
        edi_to_src_replacements = 0
    
    print(f"Source to target replacements: {src_to_edi_replacements} out of {len(source_points)} ({src_to_edi_replacements/len(source_points)*100:.2f}%)")
    print(f"Target to source replacements: {edi_to_src_replacements} out of {len(target_points)} ({edi_to_src_replacements/len(target_points)*100:.2f}%)")
    
    return filtered_src_to_edi, filtered_edi_to_src


def count_relevance(src_to_edi, edi_to_src):
    edit_to_src_all = {i:[src_index] for i, src_index in enumerate(edi_to_src)}
    # for j, edi_index in enumerate(src_to_edi):
    #     if j not in edit_to_src_all[edi_index]:
    #         edit_to_src_all[edi_index].append(j)
    return edit_to_src_all

def compute_welsch_cost_matrix(source_points, target_points, nu=None, scaling_factor=1000):
    n, m = len(source_points), len(target_points)
    euclidean_dist = ot.dist(source_points, target_points, metric='sqeuclidean')
    nu = np.median(euclidean_dist) * 0.05
    welsch_matrix = 1 - np.exp(-euclidean_dist / (2 * (nu ** 2)))
    scaled_cost_matrix = np.rint(welsch_matrix * scaling_factor).astype(int)
    # scaled_cost_matrix = np.rint(euclidean_dist * scaling_factor).astype(int)
    return scaled_cost_matrix

def solve_unbalanced_ot_with_welsch(source_points, target_points, nu=None, reg=0.1, reg_m=1.0):
    start_time = time.time()

    cost_matrix = compute_welsch_cost_matrix(source_points, target_points, nu)
    
    print(f"Cost matrix computation took {time.time() - start_time:.2f} seconds")
    
    a = np.ones(len(source_points)) / len(source_points)
    b = np.ones(len(target_points)) / len(target_points)
    
    start_time = time.time()
    P = ot.unbalanced.sinkhorn_unbalanced(a, b, cost_matrix, reg, reg_m, numItermax=5000, stopThr=1e-10 )
    print(f"OT problem solved in {time.time() - start_time:.2f} seconds")
    
    print("Extracting correspondence relationships...")
    corrs_source_to_target = np.argmax(P, axis=1)
    corrs_target_to_source = np.argmax(P, axis=0)
    
    return P, corrs_source_to_target, corrs_target_to_source

def compute_nearest_point_correspondences(source_points, target_points):
    start_time = time.time()
    
    target_tree = KDTree(target_points)
    
    distances, source_to_target = target_tree.query(source_points)
    
    source_tree = KDTree(source_points)
    
    distances, target_to_source = source_tree.query(target_points)
    
    print(f"Nearest point computation took {time.time() - start_time:.2f} seconds")
    
    return source_to_target, target_to_source

def compare_ot_and_nearest_point(save_path, output_path=None):
    data = torch.load(save_path)
    source_anchors = data['source_anchors']
    edited_anchors = data['edited_anchors']
    
    src_acr_xyz = source_anchors.numpy()
    edi_acr_xyz = edited_anchors.numpy()
    
    print(f"Source anchors: {src_acr_xyz.shape}, Edited anchors: {edi_acr_xyz.shape}")
    
    np_src_to_edi, np_edi_to_src = compute_nearest_point_correspondences(
                                    src_acr_xyz, edi_acr_xyz)
    np_edi_to_src_all = count_relevance(np_src_to_edi, np_edi_to_src)

    P, ot_src_to_edi, ot_edi_to_src = solve_unbalanced_ot_with_welsch(
                                    src_acr_xyz, edi_acr_xyz, nu=None, reg=0.1, reg_m=1.0)
    ot_src_to_edi, ot_edi_to_src = filter_ot_correspondences_by_distance(
                                    src_acr_xyz, edi_acr_xyz, 
                                    ot_src_to_edi, ot_edi_to_src,
                                    np_src_to_edi, np_edi_to_src)

    ot_edi_to_src_all = count_relevance(ot_src_to_edi, ot_edi_to_src)

    if output_path is None:
        output_path = os.path.join(os.path.dirname(save_path), "anchor_relationship.pth")
    
    result_data = {
        'ot_edi_to_src': ot_edi_to_src_all,
        'np_edi_to_src': np_edi_to_src_all,
    }
    
    torch.save(result_data, output_path)
    print(f"Anchor relationship dict saved to {output_path}")
    
    visualize_correspondences(edi_acr_xyz, src_acr_xyz, ot_edi_to_src, 
                             output_path.replace(".pth", "_ot_viz.png"), 
                             title="OT Algorithm Correspondences")
    
    visualize_correspondences(edi_acr_xyz, src_acr_xyz, np_edi_to_src, 
                             output_path.replace(".pth", "_np_viz.png"), 
                             title="Nearest Point Algorithm Correspondences")
    
    visualize_correspondence_differences(edi_acr_xyz, src_acr_xyz, 
                                        ot_edi_to_src, np_edi_to_src, 
                                        output_path.replace(".pth", "_diff_viz.png"))
    
    analyze_correspondence_statistics(
        edi_acr_xyz,
        src_acr_xyz,
        ot_edi_to_src,
        np_edi_to_src
    )

if __name__ == "__main__":
    parser = ArgumentParser(description="Comparing OT and nearest point algorithms")
    parser.add_argument("--save_anchor_path", type=str, required=True)
    args = parser.parse_args()

    compare_ot_and_nearest_point(args.save_anchor_path)