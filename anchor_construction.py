import imageio
import numpy as np
import torch
from scene import Scene
import os
import gc
import cv2
from tqdm import tqdm
import trimesh
from os import makedirs
import torchvision
from utils.anchor_utils import Random_uniform_distribution_lines_batch_efficient_resample, cal_intersection_batch2_points_with_line
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args, ModelHiddenParams,OptimizationParams 
from scene.gaussian_model import GaussianModel
from scipy.spatial import KDTree
import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
import random
import mmcv
    
def visual_point_cloud(points, name, checkpoint_path='.'):
    output_path = os.path.join(checkpoint_path, 'meshes')
    os.makedirs(output_path, exist_ok=True)
    xyz = points.detach().cpu().numpy()
    trimesh.Trimesh(xyz).export(os.path.join(output_path, 'visual_points_' + name + '.ply'))
    print('Visualize Points OK.')


def compute_neighborhood_anchors(gaussian_xyz, lines, device='cuda', batch_size=500):
    k = 3  
    n_points = gaussian_xyz.shape[0]
    
    kdtree = KDTree(gaussian_xyz.detach().cpu().numpy())
    _, nn_indices = kdtree.query(gaussian_xyz.detach().cpu().numpy(), k=k)
    nn_indices = torch.from_numpy(nn_indices).to(device)
    
    point_neighborhoods = [] 
    neighborhood_to_points = {} 
    point_to_neighborhoods = {i: [] for i in range(n_points)}  
    
    for i in range(n_points):
        neighborhood = tuple(sorted(nn_indices[i].tolist()))
        point_neighborhoods.append(neighborhood)
        
        if neighborhood not in neighborhood_to_points:
            neighborhood_to_points[neighborhood] = []
        neighborhood_to_points[neighborhood].append(i)
        
        for point_idx in neighborhood:
            if point_idx not in point_to_neighborhoods:
                point_to_neighborhoods[point_idx] = []
            if neighborhood not in point_to_neighborhoods[point_idx]:
                point_to_neighborhoods[point_idx].append(neighborhood)
    
    unique_neighborhoods = list(neighborhood_to_points.keys())
    neighborhood_to_idx = {neighborhood: idx for idx, neighborhood in enumerate(unique_neighborhoods)}
    
    point_neis = torch.zeros(n_points, k*3, device=device)
    for i in range(n_points):
        for j in range(k):
            point_neis[i, j*3:(j+1)*3] = gaussian_xyz[nn_indices[i, j]]
    
    num_lines = lines.shape[0]
    combined_norm_weights = torch.zeros((num_lines, n_points, k), device="cpu")
    combined_intersection_mask = torch.zeros((num_lines, n_points), dtype=torch.bool, device=device)

    for i in range(0, num_lines, batch_size):
        end_idx = min(i + batch_size, num_lines)
        batch_lines = lines[i:end_idx]
        
        _, batch_norm_weights, batch_intersection_mask = cal_intersection_batch2_points_with_line(
            point_neis.unsqueeze(0), batch_lines.unsqueeze(0), nnei=k
        )
        
        batch_norm_weights = batch_norm_weights.squeeze(0)  # [batch_size, n_points, k]
        batch_intersection_mask = batch_intersection_mask.squeeze(0)  # [batch_size, n_points]
        
        combined_norm_weights[i:end_idx] = batch_norm_weights.cpu()
        combined_intersection_mask[i:end_idx] = batch_intersection_mask
        
        del batch_norm_weights, batch_intersection_mask
        torch.cuda.empty_cache() 
    
    norm_weights = combined_norm_weights
    intersection_mask = combined_intersection_mask
    # print("intersection_mask_length:", len(intersection_mask))
    neighborhood_to_anchor = {}
    anchor_points = []
    anchor_to_line = {}
    
    for neighborhood_idx, neighborhood in enumerate(unique_neighborhoods):
        point_indices = neighborhood_to_points[neighborhood]
        
        point_masks = intersection_mask[:, point_indices]  # [n_lines, n_points_in_neighborhood]
        valid_lines = torch.where(torch.all(point_masks, dim=1))[0].cpu().numpy().tolist()
        
        if valid_lines:
            import random
            selected_line = random.choice(valid_lines)
            
            representative_point = point_indices[0]
            
            weights = norm_weights[selected_line, representative_point].to(device)  # [k]
            point_neighbors = point_neis[representative_point].view(k, 3)  # [k, 3]
            
            intersection = torch.sum(weights.unsqueeze(1) * point_neighbors, dim=0)
            
            anchor_idx = len(anchor_points)
            anchor_points.append(intersection)
            neighborhood_to_anchor[neighborhood_idx] = anchor_idx
            anchor_to_line[anchor_idx] = selected_line

    del norm_weights, intersection_mask
    torch.cuda.empty_cache()

    point_to_anchors = {i: [] for i in range(n_points)} 
    
    for point_idx in range(n_points):
        for neighborhood in point_to_neighborhoods[point_idx]:
            if neighborhood in neighborhood_to_idx:
                neighborhood_idx = neighborhood_to_idx[neighborhood]
                if neighborhood_idx in neighborhood_to_anchor:
                    anchor_idx = neighborhood_to_anchor[neighborhood_idx]
                    if anchor_idx not in point_to_anchors[point_idx]:
                        point_to_anchors[point_idx].append(anchor_idx)
    
    unassigned_points = [i for i, anchors in point_to_anchors.items() if not anchors]
    print("Unassigned points number: ", len(unassigned_points))
    unassigned_xyz = None
    if unassigned_points:
        unassigned_xyz = gaussian_xyz[unassigned_points]

    if unassigned_points and anchor_points:
        anchors_tensor = torch.stack(anchor_points)
        for point_idx in unassigned_points:
            point_pos = gaussian_xyz[point_idx].unsqueeze(0)
            distances = torch.norm(anchors_tensor - point_pos, dim=1)
            closest_anchor = torch.argmin(distances).item()
            point_to_anchors[point_idx].append(closest_anchor)
    
    anchors_to_points = {i: [] for i in range(len(anchor_points))}
    for point_idx, anchor_indices in point_to_anchors.items():
        for anchor_idx in anchor_indices:
            anchors_to_points[anchor_idx].append(point_idx)

    if anchor_points:
        anchors = torch.stack(anchor_points).to(device)
    else:
        anchors = torch.zeros(0, 3, device=device)
        print("Warning: No anchors found!")
    
    return anchors, neighborhood_to_anchor, point_to_anchors, anchor_to_line, anchors_to_points, unassigned_xyz

def compute_anchor_correspondences_between_clouds(source_xyz, edited_xyz, lines, device='cuda'):
    source_anchors, source_neighborhood_to_anchor, source_point_to_anchors, source_anchor_to_line, source_anchor_to_points, source_unassigned_xyz = (
        compute_neighborhood_anchors(source_xyz, lines, device=device)
    )
    
    edited_anchors, edited_neighborhood_to_anchor, edited_point_to_anchors, edited_anchor_to_line, edited_anchor_to_points, edited_unassigned_xyz = (
        compute_neighborhood_anchors(edited_xyz, lines, device=device)
    )
    
    source_points_with_anchors = sum(1 for anchors in source_point_to_anchors.values() if anchors)
    edited_points_with_anchors = sum(1 for anchors in edited_point_to_anchors.values() if anchors)
    
    avg_source_anchors_per_point = sum(len(anchors) for anchors in source_point_to_anchors.values()) / max(1, source_points_with_anchors)
    avg_edited_anchors_per_point = sum(len(anchors) for anchors in edited_point_to_anchors.values()) / max(1, edited_points_with_anchors)
    
    print(f"Source points with anchors: {source_points_with_anchors}/{len(source_point_to_anchors)} ({source_points_with_anchors/len(source_point_to_anchors)*100:.2f}%)")
    print(f"Edited points with anchors: {edited_points_with_anchors}/{len(edited_point_to_anchors)} ({edited_points_with_anchors/len(edited_point_to_anchors)*100:.2f}%)")
    print(f"Average anchors per point - Source: {avg_source_anchors_per_point:.2f}, Edited: {avg_edited_anchors_per_point:.2f}")
    # print(f"Found {len(common_lines)} corresponding anchor pairs between point clouds")
    
    return source_anchors, edited_anchors, source_point_to_anchors, edited_point_to_anchors, source_anchor_to_points, edited_anchor_to_points, source_unassigned_xyz, edited_unassigned_xyz


def compute_bounding_sphere(points):
    min_x_idx = np.argmin(points[:, 0])
    max_x_idx = np.argmax(points[:, 0])
    min_y_idx = np.argmin(points[:, 1])
    max_y_idx = np.argmax(points[:, 1])
    min_z_idx = np.argmin(points[:, 2])
    max_z_idx = np.argmax(points[:, 2])
    
    extreme_points_idx = [min_x_idx, max_x_idx, min_y_idx, max_y_idx, min_z_idx, max_z_idx]
    extreme_points = points[extreme_points_idx]
    
    max_dist = 0
    p1_idx = 0
    p2_idx = 0
    
    for i in range(len(extreme_points)):
        for j in range(i+1, len(extreme_points)):
            dist = np.sum((extreme_points[i] - extreme_points[j])**2)
            if dist > max_dist:
                max_dist = dist
                p1_idx = extreme_points_idx[i]
                p2_idx = extreme_points_idx[j]
    
    p1 = points[p1_idx]
    p2 = points[p2_idx]
    center = (p1 + p2) / 2
    radius = np.sqrt(np.sum((p1 - p2)**2)) / 2
    
    for i, point in enumerate(points):
        dist = np.sqrt(np.sum((point - center)**2))
        if dist > radius:
            direction = point - center
            direction = direction / np.linalg.norm(direction)
            new_radius = (dist + radius) / 2
            center = center + direction * (new_radius - radius)
            radius = new_radius
    
    return center, radius

def construct_anchor( opt , dataset : ModelParams, hyperparam, pipeline : PipelineParams, iteration):
    with torch.no_grad():
        device = "cuda"
        orig_gaussian = GaussianModel(dataset.sh_degree, hyperparam, opt)
        source_ply = os.path.join(dataset.model_path, "ref_frame", "time_00000.ply")
        orig_gaussian.load_ply(source_ply)
        edit_gaussian = GaussianModel(dataset.sh_degree, hyperparam, opt)
        edited_ply = os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_points.ply")
        edit_gaussian.load_ply(edited_ply)
        source_mask = torch.load(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "gs_mask.pt"))
        edited_mask = torch.load(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_mask.pt"))
        source_xyz = orig_gaussian.get_xyz[source_mask]
        edited_xyz = edit_gaussian.get_xyz[edited_mask]
        visual_point_cloud(source_xyz, "masked_source", dataset.model_path)
        visual_point_cloud(edited_xyz, "masked_edited", dataset.model_path)
        center, radius = compute_bounding_sphere(np.vstack([source_xyz.detach().cpu().numpy(), edited_xyz.detach().cpu().numpy()]))
        n_sample_line = 300000
        lines = Random_uniform_distribution_lines_batch_efficient_resample(
            torch.FloatTensor([radius]).reshape(1, 1).to(device),
            torch.from_numpy(center.astype(np.float32)).to(device).reshape(1, -1), 
            n_sample_line,
            source_xyz.view(1, -1, 3).to(device),
            edited_xyz.view(1, -1, 3).to(device),
            device).detach().view(-1, 6)
        source_anchors, edited_anchors, source_point_to_anchors, edited_point_to_anchors, source_anchor_to_points, edited_anchor_to_points, source_unassigned_xyz, edited_unassigned_xyz = \
                                                compute_anchor_correspondences_between_clouds(source_xyz, edited_xyz, lines, device)
        print(f"Generated {len(source_anchors)} anchor points for source point cloud")
        print(f"Generated {len(edited_anchors)} anchor points for edited point cloud")
             
        avg_source_controls = sum(len(points) for points in source_anchor_to_points.values()) / max(1, len(source_anchor_to_points))
        avg_edited_controls = sum(len(points) for points in edited_anchor_to_points.values()) / max(1, len(edited_anchor_to_points))
        
        print(f"Average points per anchor in source cloud: {avg_source_controls:.2f}")
        print(f"Average points per anchor in edited cloud: {avg_edited_controls:.2f}")
        
        torch.save({
            'source_anchors': source_anchors.cpu(),
            'edited_anchors': edited_anchors.cpu(),
            'source_point_to_anchors': source_point_to_anchors,
            'edited_point_to_anchors': edited_point_to_anchors,
            'source_anchor_to_points': source_anchor_to_points,
            'edited_anchor_to_points': edited_anchor_to_points
        }, os.path.join(dataset.model_path, 'anchor_points.pth'))
        
        if source_unassigned_xyz is not None:
            visual_point_cloud(source_unassigned_xyz, "source_unassigned", dataset.model_path)
        if edited_unassigned_xyz is not None:
            visual_point_cloud(edited_unassigned_xyz, "edited_unassigned", dataset.model_path)
        visual_point_cloud(source_anchors, "source_anchors", dataset.model_path)
        visual_point_cloud(edited_anchors, "edited_anchors", dataset.model_path)
        
        print(f"Anchor points and associations saved to {os.path.join(dataset.model_path, 'anchor_points.pth')}")

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Constructing anchor script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    op = OptimizationParams(parser)

    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    args = get_combined_args(parser)
    print("Constructing anchor points for: " , args.model_path)
    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)

    construct_anchor(op.extract(args),  model.extract(args), hyperparam.extract(args), pipeline.extract(args), args.iteration)