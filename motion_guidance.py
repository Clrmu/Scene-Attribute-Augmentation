import imageio
import numpy as np
import torch
from scene import Scene
import os
import cv2
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state, build_scaling_rotation
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args, ModelHiddenParams,OptimizationParams 
from scene.gaussian_model import GaussianModel
from time import time
import sys

def ensure_positive_definite(cov, epsilon=1e-4):
    batch_size = cov.shape[0]
    device = cov.device
    
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    
    min_eig = torch.clamp(torch.min(eigenvalues, dim=1)[0], min=epsilon)
    eigenvalues = torch.clamp(eigenvalues, min=epsilon)
    
    eigenvalues_diag = torch.zeros_like(cov)
    for i in range(batch_size):
        eigenvalues_diag[i] = torch.diag(eigenvalues[i])
    
    reconstructed_cov = torch.bmm(
        torch.bmm(eigenvectors, eigenvalues_diag),
        eigenvectors.transpose(1, 2)
    )
    
    return reconstructed_cov

def compute_weights(select_xyz, select_scales, select_rots, select_opacity, edited_point, alpha=1.0, epsilon=1e-5, scaling_factor=10):
    device = select_xyz.device
    n_points = select_xyz.shape[0]
    
    edited_point_expanded = edited_point.unsqueeze(0).expand(n_points, -1)
    
    diff = edited_point_expanded - select_xyz  # [N, 3]
    diff_expanded = diff.unsqueeze(-1)  # [N, 3, 1]
    
    scaling = torch.exp(select_scales) * scaling_factor # [N, 3]
    scaling = torch.clamp(scaling, min=epsilon)
    scaling = torch.mean(scaling, dim=1, keepdim=True).expand(-1, 3)
    L = build_scaling_rotation(scaling, select_rots)  # [N, 3, 3]
    cov = torch.bmm(L, L.transpose(1, 2))  # [N, 3, 3]
    
    # identity = torch.eye(3, device=device).unsqueeze(0).expand(n_points, -1, -1)
    # cov = cov + identity * epsilon  # [N, 3, 3]
    eigenvalues = torch.linalg.eigvalsh(cov)
    if torch.any(eigenvalues <= 0):
        sys.exit(0)
    
    try:
        L_chol = torch.linalg.cholesky(cov)
        diff_solve = torch.triangular_solve(diff_expanded, L_chol, upper=False)[0]
        mahalanobis_dist_squared = torch.sum(diff_solve**2, dim=1).squeeze()
    except Exception as e:
        sys.exit(0)
        # cov = ensure_positive_definite(cov, epsilon=epsilon)
        # cov_inverse = torch.inverse(cov)
        # temp = torch.bmm(cov_inverse, diff_expanded)
        # mahalanobis_dist_squared = torch.bmm(diff_expanded.transpose(1, 2), temp).squeeze()
    mahalanobis_dist_squared = mahalanobis_dist_squared / mahalanobis_dist_squared.max()
    weights = select_opacity.squeeze()*torch.exp(-alpha * mahalanobis_dist_squared)
    if not torch.all(torch.isfinite(weights)):
        print("weights has infinite value!")
        print("cov:", cov)
        print("mahalanobis_dist_squared: ", mahalanobis_dist_squared)
        print("weights:", weights)
        sys.exit(1)
    weights = torch.where(torch.isfinite(weights), weights, torch.zeros_like(weights))
    
    if torch.all(weights == 0).item():
        print("weights equals to zero!")
        print("mahalanobis_dist_squared: ", mahalanobis_dist_squared)
        print("weights:", weights)
        sys.exit(2)
    return weights

def guide_edited_gaussian_vectorized(opt, dataset: ModelParams, hyperparam, iteration: int, pipeline: PipelineParams, guide_type="ot"):
    with torch.no_grad():
        save_dir = os.path.join(dataset.model_path, "edit_perframe_gaussians_" + guide_type)
        os.makedirs(save_dir, exist_ok=True)
        
        gaussians = GaussianModel(dataset.sh_degree, hyperparam, opt)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        dyn_mask = (gaussians.get_dynamic > gaussians.dynamic_thro).squeeze(1)
        
        orig_gaussian = GaussianModel(dataset.sh_degree, hyperparam, opt)
        source_ply = os.path.join(dataset.model_path, "ref_frame", "time_00000.ply")
        orig_gaussian.load_ply(source_ply)
        
        edit_gaussian = GaussianModel(dataset.sh_degree, hyperparam, opt)
        edited_ply = os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_points.ply")
        edit_gaussian.load_ply(edited_ply)
        
        source_mask = torch.load(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "gs_mask.pt"))
        edited_mask = torch.load(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_mask.pt"))

        source_xyz = gaussians._xyz
        source_scaling = gaussians._scaling
        source_rotation = gaussians._rotation
        source_opacity = gaussians._opacity
        source_shs = gaussians.get_features

        ref_xyz = orig_gaussian._xyz[source_mask]
        ref_scaling = orig_gaussian._scaling[source_mask]
        ref_rotation = orig_gaussian._rotation[source_mask]
        ref_opacity = orig_gaussian.get_opacity[source_mask]
        edited_xyz = edit_gaussian._xyz[edited_mask]

        anchors_data = torch.load(os.path.join(dataset.model_path, "anchor_points.pth"))
        acr_relate = torch.load(os.path.join(dataset.model_path, "anchor_relationship.pth"))
        edited_point_to_anchors = anchors_data["edited_point_to_anchors"]
        source_anchor_to_points = anchors_data["source_anchor_to_points"]
        acr_edi_to_src = acr_relate[guide_type + "_edi_to_src"]

        target_num = len(edited_xyz)
        points_edi_to_src = {i:[] for i in range(target_num)}
        for edi_gau_idx in range(target_num):
            temp_src_points = set()
            edi_acr_idx_list = edited_point_to_anchors[edi_gau_idx]
            for edi_acr_idx in edi_acr_idx_list:
                src_acr_idx_list = acr_edi_to_src.get(edi_acr_idx, [])
                for src_acr_idx in src_acr_idx_list:
                    temp_src_points.update(source_anchor_to_points[src_acr_idx])
            points_edi_to_src[edi_gau_idx] = list(temp_src_points)
        
        total_correspondences = sum(len(src_points) for src_points in points_edi_to_src.values())
        print(f"Total correspondences: {total_correspondences}")
        
        row_indices = []  
        col_indices = [] 
        
        for edi_idx, src_points in points_edi_to_src.items():
            row_indices.extend([edi_idx] * len(src_points))
            col_indices.extend(src_points)
        
        row_indices = torch.tensor(row_indices, dtype=torch.long, device="cuda")
        col_indices = torch.tensor(col_indices, dtype=torch.long, device="cuda")
        
        print(f"Sparse matrix shape: {target_num} x {len(ref_xyz)}")
        
        viewpoint_stack = scene.getTestCameras()
        
        # 预计算权重矩阵
        print("Computing sparse weight matrix...")
        weight_values = torch.zeros(len(row_indices), device="cuda")
        
        for i, (edi_idx, src_idx) in enumerate(zip(row_indices.cpu().numpy(), col_indices.cpu().numpy())):
            if i == 0 or edi_idx != prev_edi_idx:
                # 新的编辑点，计算权重
                src_points = points_edi_to_src[edi_idx]
                if src_points:
                    weights = compute_weights(
                        select_xyz=ref_xyz[src_points],
                        select_scales=ref_scaling[src_points],
                        select_rots=ref_rotation[src_points],
                        select_opacity=ref_opacity[src_points],
                        edited_point=edited_xyz[edi_idx],
                        alpha=1.0
                    )
                    normalized_weights = weights / (weights.sum() + 1e-8)
                    
                    # 找到这个编辑点的所有对应关系
                    mask = (row_indices == edi_idx)
                    weight_values[mask] = normalized_weights
            
            prev_edi_idx = edi_idx
        
        sparse_weights = torch.sparse_coo_tensor(
            torch.stack([row_indices, col_indices]), 
            weight_values, 
            (target_num, len(ref_xyz)),
            device="cuda"
        ).coalesce()
        
        print("Sparse weight matrix constructed")
        
        all_deform_xyz = torch.zeros_like(source_xyz, dtype=gaussians.get_xyz.dtype, device="cuda")
        all_deform_scales = torch.zeros_like(source_scaling, dtype=gaussians.get_xyz.dtype, device="cuda")
        all_deform_rot = torch.zeros_like(source_rotation, dtype=gaussians.get_xyz.dtype, device="cuda")
        
        for idx, viewpoint_cam in enumerate(tqdm(viewpoint_stack, desc="Processing frames")):
            time_tensor = torch.tensor(viewpoint_cam.time).to(source_xyz.device).repeat(source_xyz.shape[0], 1)
      
            all_deform_xyz[dyn_mask], all_deform_scales[dyn_mask], all_deform_rot[dyn_mask], _, _ = \
                gaussians._FDhash(source_xyz[dyn_mask], source_scaling[dyn_mask], source_rotation[dyn_mask], 
                                source_opacity[dyn_mask], source_shs[dyn_mask], time_tensor[dyn_mask])
            all_deform_xyz[~dyn_mask] = source_xyz[~dyn_mask]
            all_deform_scales[~dyn_mask] = source_scaling[~dyn_mask]
            all_deform_rot[~dyn_mask] = source_rotation[~dyn_mask]

            # 计算delta
            target_delta_xyz = all_deform_xyz[source_mask] - ref_xyz
            target_delta_log_scales = torch.exp(all_deform_scales[source_mask]) / torch.exp(source_scaling[source_mask])
            target_delta_rot = all_deform_rot[source_mask] - source_rotation[source_mask]
            
            # 使用稀疏矩阵乘法一次性计算所有编辑点的更新
            target_edit_dx = torch.sparse.mm(sparse_weights, target_delta_xyz)  # [target_num, 3]
            target_edit_ds = torch.sparse.mm(sparse_weights, target_delta_log_scales)  # [target_num, 3]
            target_edit_dr = torch.sparse.mm(sparse_weights, target_delta_rot)  # [target_num, 4]
     
            untarget_dx = all_deform_xyz[~source_mask] - orig_gaussian._xyz[~source_mask]
            untarget_ds = torch.exp(all_deform_scales[~source_mask]) / torch.exp(orig_gaussian._scaling[~source_mask])
            untarget_dr = all_deform_rot[~source_mask] - orig_gaussian._rotation[~source_mask]
            
            edited_xyz_delta = torch.cat([target_edit_dx, untarget_dx], dim=0)
            edited_scaling_delta = torch.cat([target_edit_ds, untarget_ds], dim=0)
            edited_rotation_delta = torch.cat([target_edit_dr, untarget_dr], dim=0)
     
            gaussian_data = {
                'dx': edited_xyz_delta.cpu(),
                'ds': edited_scaling_delta.cpu(),
                'dr': edited_rotation_delta.cpu()
            }
            torch.save(gaussian_data, os.path.join(save_dir, '{0:05d}'.format(idx) + '.pt'))
        
        save_gaussians_path = os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_points_reorder.ply")
        edit_gaussian_reorder = GaussianModel(dataset.sh_degree, hyperparam, opt)
        edit_gaussian_reorder._xyz = torch.cat([edit_gaussian._xyz[edited_mask], orig_gaussian._xyz[~source_mask]], dim=0)
        edit_gaussian_reorder._scaling = torch.cat([edit_gaussian._scaling[edited_mask], orig_gaussian._scaling[~source_mask]], dim=0)
        edit_gaussian_reorder._rotation = torch.cat([edit_gaussian._rotation[edited_mask], orig_gaussian._rotation[~source_mask]], dim=0)
        edit_gaussian_reorder._opacity = torch.cat([edit_gaussian._opacity[edited_mask], orig_gaussian._opacity[~source_mask]], dim=0)
        edit_gaussian_reorder._features_dc = torch.cat([edit_gaussian._features_dc[edited_mask], orig_gaussian._features_dc[~source_mask]], dim=0)
        edit_gaussian_reorder._features_rest = torch.cat([edit_gaussian._features_rest[edited_mask], orig_gaussian._features_rest[~source_mask]], dim=0)
        edit_gaussian_reorder.save_ply(save_gaussians_path)


def guide_edited_gaussian( opt , dataset : ModelParams, hyperparam, iteration : int, pipeline : PipelineParams, guide_type="ot"):
    with torch.no_grad():
        save_dir = os.path.join(dataset.model_path, "edit_perframe_gaussians_" + guide_type)
        os.makedirs(save_dir, exist_ok=True)
        gaussians = GaussianModel(dataset.sh_degree, hyperparam, opt)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        cam_type=scene.dataset_type
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        dyn_mask= ( gaussians.get_dynamic > gaussians.dynamic_thro ).squeeze(1)
        orig_gaussian = GaussianModel(dataset.sh_degree, hyperparam, opt)
        source_ply = os.path.join(dataset.model_path, "ref_frame", "time_00000.ply")
        orig_gaussian.load_ply(source_ply)
        edit_gaussian = GaussianModel(dataset.sh_degree, hyperparam, opt)
        edited_ply = os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_points.ply")
        edit_gaussian.load_ply(edited_ply)
        source_mask = torch.load(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "gs_mask.pt"))
        edited_mask = torch.load(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_mask.pt"))

        assert len(orig_gaussian._xyz[~source_mask]) == len(edit_gaussian._xyz[~edited_mask])

        source_xyz = gaussians._xyz
        source_scaling = gaussians._scaling
        source_rotation = gaussians._rotation
        source_opacity = gaussians._opacity
        source_shs = gaussians.get_features

        ref_xyz = orig_gaussian._xyz[source_mask]
        ref_scaling = orig_gaussian._scaling[source_mask]
        ref_rotation = orig_gaussian._rotation[source_mask]
        ref_opacity = orig_gaussian.get_opacity[source_mask]

        edited_xyz = edit_gaussian._xyz[edited_mask]
        edited_scaling = edit_gaussian._scaling[edited_mask]
        edited_rotation = edit_gaussian._rotation[edited_mask]


        anchors_data = torch.load(os.path.join(dataset.model_path, "anchor_points.pth"))
        acr_relate = torch.load(os.path.join(dataset.model_path, "anchor_relationship.pth"))

        edited_point_to_anchors = anchors_data["edited_point_to_anchors"]
        source_anchor_to_points = anchors_data["source_anchor_to_points"]
        acr_edi_to_src = acr_relate[guide_type + "_edi_to_src"]

        target_num = len(edited_xyz)
        points_edi_to_src = {i:[] for i in range(target_num)}
        for edi_gau_idx in range(target_num):
            temp_src_points = set()
            edi_acr_idx_list = edited_point_to_anchors[edi_gau_idx]
            for edi_acr_idx in edi_acr_idx_list:
                src_acr_idx_list = acr_edi_to_src.get(edi_acr_idx)
                for src_acr_idx in src_acr_idx_list:
                    temp_src_points.update(source_anchor_to_points[src_acr_idx])
            points_edi_to_src[edi_gau_idx] = list(temp_src_points)

        viewpoint_stack = scene.getTestCameras()
        weigths_dict = {}
        all_deform_xyz = torch.zeros_like(source_xyz, dtype=gaussians.get_xyz.dtype, device="cuda")
        all_deform_scales = torch.zeros_like(source_scaling, dtype=gaussians.get_xyz.dtype, device="cuda")
        all_deform_rot = torch.zeros_like(source_rotation, dtype=gaussians.get_xyz.dtype, device="cuda")        
        for idx, viewpoint_cam in enumerate(tqdm(viewpoint_stack, desc="Guiding motion progress")):
            time = torch.tensor(viewpoint_cam.time).to(source_xyz.device).repeat(source_xyz.shape[0], 1)
          
            all_deform_xyz[dyn_mask], all_deform_scales[dyn_mask], all_deform_rot[dyn_mask], _, _ \
                = gaussians._FDhash(source_xyz[dyn_mask], source_scaling[dyn_mask], source_rotation[dyn_mask], source_opacity[dyn_mask], source_shs[dyn_mask], time[dyn_mask])
            all_deform_xyz[~dyn_mask], all_deform_scales[~dyn_mask], all_deform_rot[~dyn_mask] \
                = source_xyz[~dyn_mask], source_scaling[~dyn_mask], source_rotation[~dyn_mask]

            target_delta_xyz = all_deform_xyz[source_mask] - ref_xyz
            target_delta_log_scales = torch.exp(all_deform_scales[source_mask]) / (torch.exp(source_scaling[source_mask]))
            target_delta_rot = all_deform_rot[source_mask] - source_rotation[source_mask]
           
            
            xyz_updates = []
            scaling_updates = []
            rotation_updates = []
            for edi_gau_idx in range(target_num):
                src_gau_idx = points_edi_to_src[edi_gau_idx]
                if edi_gau_idx not in weigths_dict:
                    weights = compute_weights(
                        select_xyz=ref_xyz[src_gau_idx],
                        select_scales=ref_scaling[src_gau_idx],
                        select_rots=ref_rotation[src_gau_idx],
                        select_opacity=ref_opacity[src_gau_idx],
                        edited_point=edited_xyz[edi_gau_idx],
                        alpha=1.0
                    )
                    # weights = torch.ones(len(ref_xyz[src_gau_idx])).to("cuda")
                    normalized_weights = weights / (weights.sum())
                    # print("normal_weights: ", normalized_weights)
                    normalized_weights = normalized_weights.unsqueeze(1)
                    weigths_dict[edi_gau_idx] = normalized_weights
                else:
                    normalized_weights = weigths_dict[edi_gau_idx]
  
                delta_xyz_batch = target_delta_xyz[src_gau_idx]
                delta_log_scales_batch = target_delta_log_scales[src_gau_idx]
                delta_rot_batch = target_delta_rot[src_gau_idx]
                weighted_delta_xyz = (normalized_weights * delta_xyz_batch).sum(dim=0)
                weighted_delta_log_scales = (normalized_weights * delta_log_scales_batch).sum(dim=0)
                if not torch.isfinite(weighted_delta_log_scales).all():
                    print(f"weight_delta_scales has invalid values (NaN or Inf)!")
                    sys.exit(0)
                weighted_delta_rot = (normalized_weights * delta_rot_batch).sum(dim=0)
                
                xyz_updates.append(weighted_delta_xyz)
                scaling_updates.append(weighted_delta_log_scales)
                rotation_updates.append(weighted_delta_rot)
            
            target_edit_dx = torch.stack(xyz_updates)
            target_edit_ds = torch.stack(scaling_updates)
            target_edit_dr = torch.stack(rotation_updates)
            untarget_dx = all_deform_xyz[~source_mask] - orig_gaussian._xyz[~source_mask]
            untarget_ds = torch.exp(all_deform_scales[~source_mask]) / (torch.exp(orig_gaussian._scaling[~source_mask]))
            untarget_dr = all_deform_rot[~source_mask] - orig_gaussian._rotation[~source_mask]
          
            edited_xyz_delta = torch.cat([target_edit_dx, untarget_dx], dim=0)
            edited_scaling_delta = torch.cat([target_edit_ds, untarget_ds], dim=0)
            edited_rotation_delta = torch.cat([target_edit_dr, untarget_dr], dim=0)
            if not torch.isfinite(edited_xyz_delta).all():
                print(f"means3D has invalid values (NaN or Inf)!")
                sys.exit(0)
            if not torch.isfinite(edited_scaling_delta).all():
                print(f"scales has invalid values (NaN or Inf)!")
                sys.exit(0)
            if not torch.isfinite(edited_rotation_delta).all():
                print(f"rotations has invalid values (NaN or Inf)!")
                sys.exit(0)
        
            gaussian_data = {
                'dx': edited_xyz_delta.cpu(),
                'ds': edited_scaling_delta.cpu(),
                'dr': edited_rotation_delta.cpu()
            }
            torch.save(gaussian_data, os.path.join(save_dir, '{0:05d}'.format(idx) + '.pt'))
        
        save_gaussians_path = os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_points_reorder.ply")
        edit_gaussian_reorder = GaussianModel(dataset.sh_degree, hyperparam, opt)
        edit_gaussian_reorder._xyz = torch.cat([edit_gaussian._xyz[edited_mask], orig_gaussian._xyz[~source_mask]], dim=0)
        edit_gaussian_reorder._scaling = torch.cat([edit_gaussian._scaling[edited_mask], orig_gaussian._scaling[~source_mask]], dim=0)
        edit_gaussian_reorder._rotation = torch.cat([edit_gaussian._rotation[edited_mask], orig_gaussian._rotation[~source_mask]], dim=0)
        edit_gaussian_reorder._opacity = torch.cat([edit_gaussian._opacity[edited_mask], orig_gaussian._opacity[~source_mask]], dim=0)
        edit_gaussian_reorder._features_dc = torch.cat([edit_gaussian._features_dc[edited_mask], orig_gaussian._features_dc[~source_mask]], dim=0)
        edit_gaussian_reorder._features_rest = torch.cat([edit_gaussian._features_rest[edited_mask], orig_gaussian._features_rest[~source_mask]], dim=0)
        edit_gaussian_reorder.save_ply(save_gaussians_path)


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Guiding motion script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    op = OptimizationParams(parser)

    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    args = get_combined_args(parser)
    print("Guiding motion for: " , args.model_path)
    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)

    guide_edited_gaussian_vectorized(op.extract(args),  model.extract(args), hyperparam.extract(args), args.iteration, pipeline.extract(args))